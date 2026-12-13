//! DFlash 2 block speculation, next to MTP.
//!
//! A round starts when the caller passes `next`, the greedy token the
//! previous round (or the prefill) emitted, at position `n`. The draft
//! ([`Dflash`]) proposes a block after it from its context of committed
//! target rows; the target verifies `[next, p1 .. p(w-1)]` in one call
//! ([`Model::verify`] on the fused path, the exact K-row op-path
//! [`Model::verify_rows`] with replay rollback otherwise); the longest prefix
//! of proposals equal to the target's greedy
//! tokens is accepted and the target's token after it is the bonus. The main
//! cache keeps `next` and the accepted proposals, and the target rows the
//! verification captured for those positions become the draft's next context.
//!
//! The round logic ([`run_round`]) is generic over a [`RoundTarget`] and a
//! [`RoundDraft`], so it is tested with a toy target; [`DflashRounds`] binds
//! it to a [`Model`] and a [`Dflash`].
//!
//! Greedy output is plain greedy decoding's whenever the verification is
//! (the bench's gate, `TACHYON_ROWS_PAD=8`).
//!
//! What a round verifies and when it falls back to plain steps is the
//! [`RoundPolicy`] (`policy.rs`); with no switch set it is the fixed-width round.
//!
//! The captures are recorded on both layer stacks: the op-by-op layers and the
//! fused Metal kernels ([`Model::verify`] with its `partial` caches for the
//! keep). A fused model verifies on the fused path, any other
//! on the op path ([`Block::run`]).

use std::path::Path;
use std::time::Instant;

use tachyon_core::Error;
use tachyon_model::qwen4::{
    Cache, Dflash, DflashCache, DflashLoad, Model, Mtp, argmax_rows, capture_aux,
};

use crate::mtp_rounds::{Block, MtpRounds, RoundTiming, leading_rows};
use crate::sample::SampleParams;
use crate::spec::{PositionStats, prefix_accept};
use crate::spec_sample::{
    DraftDist, HostSampler, Rng, RowPenalty, TopK, Verify, device_topk, dist_from_topk,
};

mod policy;
mod sampled;
pub use policy::{CopyConfig, GiveUp, Plan, PolicyConfig, PolicyCounters, RoundPolicy};
pub use sampled::{DraftSampling, run_sampled_round};

type R<T> = Result<T, Error>;

/// Verification width (`next` plus proposals): `TACHYON_DFLASH_WIDTH`, else
/// the draft's block (8 for the RadixArk draft), between 2 and the block.
pub fn dflash_width(block: usize) -> usize {
    dflash_width_from(&|k| std::env::var(k).ok(), block)
}

/// [`dflash_width`] over a lookup.
pub fn dflash_width_from(get: &dyn Fn(&str) -> Option<String>, block: usize) -> usize {
    get("TACHYON_DFLASH_WIDTH")
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(block)
        .clamp(2, block.max(2))
}

/// The verifying side of a round.
pub trait RoundTarget {
    /// The rows captured for the draft's context, one per verified position.
    type Aux;

    /// Run `ids` as consecutive positions after the committed ones: the
    /// greedy token after each row, and the captured rows. Afterwards the
    /// target holds all `ids.len()` positions.
    fn verify(&mut self, ids: &[u32]) -> R<(Vec<u32>, Self::Aux)>;

    /// Shorten the target to the first `keep` positions of the last
    /// [`Self::verify`] (`1 <= keep <=` what it holds).
    fn keep(&mut self, keep: usize) -> R<()>;

    /// The first `keep` rows of `aux`.
    fn trim(&self, aux: &Self::Aux, keep: usize) -> R<Self::Aux>;

    /// One plain step for `token`: the greedy token after it and its captured
    /// row; the target then holds `token`. Verifying `token` alone by default.
    fn plain(&mut self, token: u32) -> R<(u32, Self::Aux)> {
        let (greedy, aux) = self.verify(&[token])?;
        Ok((greedy[0], aux))
    }

    /// [`Self::plain`]. With `chain` the next plain step is certain, and the
    /// target may start the step for the token it returns before reading
    /// that token back; the next call, for that token, completes it. Any
    /// other call drops the started step.
    fn plain_chained(&mut self, token: u32, chain: bool) -> R<(u32, Self::Aux)> {
        let _ = chain;
        self.plain(token)
    }

    /// [`Self::verify`] for a sampled request: each row's top-k as the
    /// sampler `p` sees it, after the row's `penalty`.
    fn verify_topk(
        &mut self,
        _ids: &[u32],
        _p: &SampleParams,
        _penalty: Option<&RowPenalty>,
    ) -> R<(Vec<TopK>, Self::Aux)> {
        Err(Error::InvalidConfig(
            "this target has no sampled verification".into(),
        ))
    }

    /// [`Self::plain`] for a sampled request.
    fn plain_topk(
        &mut self,
        token: u32,
        p: &SampleParams,
        penalty: Option<&RowPenalty>,
    ) -> R<(TopK, Self::Aux)> {
        let (mut top, aux) = self.verify_topk(&[token], p, penalty)?;
        Ok((top.swap_remove(0), aux))
    }

    /// A plain step for a sampled request without penalties, drawn on the
    /// target: the token after `token` sampled with `p` from the key of a
    /// `seeds()` value, and its captured row. With `chain` the target may
    /// start the next step for the drawn token, with its own seed, before
    /// reading the token back, as [`Self::plain_chained`] does. `None`: the
    /// target cannot draw; take [`Self::plain_topk`].
    fn plain_drawn(
        &mut self,
        _token: u32,
        _p: &SampleParams,
        _seeds: &mut dyn FnMut() -> u64,
        _chain: bool,
    ) -> R<Option<(u32, Self::Aux)>> {
        Ok(None)
    }
}

/// The drafting side of a round.
pub trait RoundDraft<A> {
    /// Committed positions the draft's context covers.
    fn context_len(&self) -> usize;

    /// Up to `block - 1` proposals after `anchor`.
    fn propose(&mut self, anchor: u32) -> R<Vec<u32>>;

    /// Add the next committed positions' captured rows to the context.
    fn append(&mut self, aux: &A) -> R<()>;

    /// The draft's confidence in each proposal of the last [`Self::propose`],
    /// in `0..=1`; empty when it has none.
    fn confidence(&self) -> &[f32] {
        &[]
    }

    /// [`Self::append`] that may wait until the next proposal (plain steps).
    fn defer(&mut self, aux: &A) -> R<()> {
        self.append(aux)
    }

    /// Proposals for a sampled request and the distribution each was drawn
    /// from; [`Self::confidence`] then describes them. By default the
    /// deterministic proposals of [`Self::propose`].
    fn propose_sampled(
        &mut self,
        anchor: u32,
        _temperature: f32,
        _rng: &mut Rng,
    ) -> R<(Vec<u32>, Vec<DraftDist>)> {
        let proposals = self.propose(anchor)?;
        let q = vec![DraftDist::Point; proposals.len()];
        Ok((proposals, q))
    }
}

/// One round: propose, verify `[next, drafts]`, accept the longest matching
/// prefix, commit it in the target and the draft context. Returns the
/// emitted tokens (accepted proposals, then the bonus: at least one); the
/// target then holds `next` and every emitted token but the last.
pub fn run_round<T: RoundTarget, D: RoundDraft<T::Aux>>(
    width: usize,
    target: &mut T,
    draft: &mut D,
    next: u32,
    stats: &mut PositionStats,
    timing: &mut RoundTiming,
) -> R<Vec<u32>> {
    run_round_with(
        &mut RoundPolicy::fixed(width),
        target,
        draft,
        next,
        stats,
        timing,
    )
}

/// [`run_round`] as `policy` plans it: a plain step, or a round of the width
/// it chooses over the draft's proposals (cut by its confidence) or a copy.
pub fn run_round_with<T: RoundTarget, D: RoundDraft<T::Aux>>(
    policy: &mut RoundPolicy,
    target: &mut T,
    draft: &mut D,
    next: u32,
    stats: &mut PositionStats,
    timing: &mut RoundTiming,
) -> R<Vec<u32>> {
    let t0 = Instant::now();
    let (width, copy) = match policy.begin(next) {
        Plan::Plain => {
            let chain = policy.plain_next();
            let (greedy, aux) = target.plain_chained(next, chain)?;
            draft.defer(&aux)?;
            timing.verify += t0.elapsed();
            policy.after_plain(t0.elapsed().as_secs_f64());
            return Ok(vec![greedy]);
        }
        Plan::Round { width, copy } => (width, copy),
    };
    let copied = copy.is_some();
    let mut proposals = match copy {
        Some(chain) => chain,
        None => {
            let mut proposals = draft.propose(next)?;
            policy.cut(&mut proposals, draft.confidence());
            proposals
        }
    };
    proposals.truncate(width.saturating_sub(1));
    let gamma = proposals.len();
    let t1 = Instant::now();
    let mut ids = Vec::with_capacity(gamma + 1);
    ids.push(next);
    ids.extend_from_slice(&proposals);
    let (greedy, aux) = target.verify(&ids)?;
    if greedy.len() != ids.len() {
        return Err(Error::Mlx(format!(
            "verification returned {} tokens for {} rows",
            greedy.len(),
            ids.len()
        )));
    }
    let t2 = Instant::now();
    let accepted = prefix_accept(&proposals, &greedy[..gamma]);
    let keep = accepted + 1;
    target.keep(keep)?;
    draft.append(&target.trim(&aux, keep)?)?;
    if gamma > 0 {
        stats.record(gamma, accepted);
    }
    timing.draft += t1 - t0;
    timing.verify += t2 - t1;
    timing.commit += t2.elapsed();
    policy.after_round(&proposals, accepted, copied, t0.elapsed().as_secs_f64());
    Ok(greedy[..keep].to_vec())
}

/// A greedy plain step submitted for the token the previous plain step gave,
/// before that token was read back (the give-up guard's holds), so the
/// device does not wait for the host between plain tokens, as in plain
/// decoding with lookahead.
pub(crate) struct PlainAhead {
    /// The cache before the step: rolled back to if the step goes unused.
    before: Cache,
    /// The token the step consumed.
    input: u32,
    /// Its greedy (or drawn) token, on the device.
    output: tachyon_mlx::MlxArray,
    /// Its captured row.
    aux: tachyon_mlx::MlxArray,
    /// Whether `output` was drawn by [`RoundTarget::plain_drawn`].
    drawn: bool,
}

/// [`Model`] and its [`Cache`] as a [`RoundTarget`]: the K-row op-path
/// verification with the draft's captures.
struct ModelTarget<'a> {
    model: &'a Model,
    cache: &'a mut Cache,
    capture: &'a [usize],
    /// The last verification and how many of its positions the cache holds.
    last: &'a mut Option<(Block, usize)>,
    ahead: &'a mut Option<PlainAhead>,
}

impl ModelTarget<'_> {
    /// Roll a started plain step back: the next call is not for its token.
    fn drop_ahead(&mut self) {
        if let Some(a) = self.ahead.take() {
            self.cache.rollback(a.before);
        }
    }
}

impl RoundTarget for ModelTarget<'_> {
    type Aux = tachyon_mlx::MlxArray;

    fn plain_chained(&mut self, token: u32, chain: bool) -> R<(u32, Self::Aux)> {
        *self.last = None;
        let (idx, aux) = match self.ahead.take_if(|a| a.input == token && !a.drawn) {
            Some(a) => (a.output, a.aux),
            None => {
                self.drop_ahead();
                capture_aux(self.capture, || {
                    self.model.forward_cached(self.cache, &[token])?.argmax()
                })?
            }
        };
        if !chain || !self.model.device_step_supported() {
            return Ok((idx.item_i32()? as u32, aux));
        }
        tachyon_mlx::async_eval(&[&idx, &aux])?;
        let before = self.cache.mark()?;
        let next = capture_aux(self.capture, || {
            let output = self.model.step_device(self.cache, &idx)?.argmax()?;
            tachyon_mlx::async_eval(&[&output])?;
            Ok(output)
        });
        let greedy = idx.item_i32()? as u32;
        match next {
            Ok((output, next_aux)) => {
                tachyon_mlx::async_eval(&[&next_aux])?;
                self.cache.resolve_lazy(greedy);
                *self.ahead = Some(PlainAhead {
                    before,
                    input: greedy,
                    output,
                    aux: next_aux,
                    drawn: false,
                });
            }
            Err(_) => self.cache.rollback(before),
        }
        Ok((greedy, aux))
    }

    fn verify(&mut self, ids: &[u32]) -> R<(Vec<u32>, Self::Aux)> {
        self.drop_ahead();
        *self.last = None;
        let (block, aux) = capture_aux(self.capture, || Block::run(self.model, self.cache, ids))?;
        let greedy = argmax_rows(block.logits())?;
        *self.last = Some((block, ids.len()));
        Ok((greedy, aux))
    }

    fn keep(&mut self, keep: usize) -> R<()> {
        if let Some((block, held)) = self.last
            && keep < *held
        {
            block.keep(self.model, self.cache, keep, *held)?;
            *held = keep;
        }
        Ok(())
    }

    fn trim(&self, aux: &Self::Aux, keep: usize) -> R<Self::Aux> {
        leading_rows(aux, keep)
    }

    fn plain(&mut self, token: u32) -> R<(u32, Self::Aux)> {
        self.drop_ahead();
        *self.last = None;
        capture_aux(self.capture, || {
            let logits = self.model.forward_cached(self.cache, &[token])?;
            Ok(argmax_rows(&logits)?[0])
        })
    }

    fn verify_topk(
        &mut self,
        ids: &[u32],
        p: &SampleParams,
        penalty: Option<&RowPenalty>,
    ) -> R<(Vec<TopK>, Self::Aux)> {
        self.drop_ahead();
        *self.last = None;
        let (block, aux) = capture_aux(self.capture, || Block::run(self.model, self.cache, ids))?;
        let top = device_topk(block.logits(), p, penalty)?;
        *self.last = Some((block, ids.len()));
        Ok((top, aux))
    }

    fn plain_topk(
        &mut self,
        token: u32,
        p: &SampleParams,
        penalty: Option<&RowPenalty>,
    ) -> R<(TopK, Self::Aux)> {
        self.drop_ahead();
        *self.last = None;
        capture_aux(self.capture, || {
            let logits = self.model.forward_cached(self.cache, &[token])?;
            Ok(device_topk(&logits, p, penalty)?.swap_remove(0))
        })
    }

    fn plain_drawn(
        &mut self,
        token: u32,
        p: &SampleParams,
        seeds: &mut dyn FnMut() -> u64,
        chain: bool,
    ) -> R<Option<(u32, Self::Aux)>> {
        if !self.model.device_step_supported() {
            return Ok(None);
        }
        *self.last = None;
        let draw = |logits: &tachyon_mlx::MlxArray, seed: u64| {
            crate::sample::sample_row(logits, p, &tachyon_mlx::random_key(seed)?)
        };
        let (idx, aux) = match self.ahead.take_if(|a| a.input == token && a.drawn) {
            Some(a) => (a.output, a.aux),
            None => {
                self.drop_ahead();
                let seed = seeds();
                capture_aux(self.capture, || {
                    draw(&self.model.forward_cached(self.cache, &[token])?, seed)
                })?
            }
        };
        if !chain {
            return Ok(Some((idx.item_i32()? as u32, aux)));
        }
        tachyon_mlx::async_eval(&[&idx, &aux])?;
        let before = self.cache.mark()?;
        let seed = seeds();
        let next = capture_aux(self.capture, || {
            let output = draw(&self.model.step_device(self.cache, &idx)?, seed)?;
            tachyon_mlx::async_eval(&[&output])?;
            Ok(output)
        });
        let drawn = idx.item_i32()? as u32;
        match next {
            Ok((output, next_aux)) => {
                tachyon_mlx::async_eval(&[&next_aux])?;
                self.cache.resolve_lazy(drawn);
                *self.ahead = Some(PlainAhead {
                    before,
                    input: drawn,
                    output,
                    aux: next_aux,
                    drawn: true,
                });
            }
            Err(_) => self.cache.rollback(before),
        }
        Ok(Some((drawn, aux)))
    }
}

struct ModelDraft<'a> {
    draft: &'a Dflash,
    model: &'a Model,
    cache: &'a mut DflashCache,
    /// Rows of plain steps the context has not taken yet, and their count.
    pending: &'a mut Vec<tachyon_mlx::MlxArray>,
    pending_rows: &'a mut usize,
    confidence: &'a mut Vec<f32>,
    sampling: DraftSampling,
}

impl ModelDraft<'_> {
    fn flush(&mut self) -> R<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let rows: Vec<&tachyon_mlx::MlxArray> = self.pending.iter().collect();
        let all = tachyon_mlx::concatenate(&rows, 1)?;
        self.pending.clear();
        *self.pending_rows = 0;
        self.draft.append_context(self.cache, &all)
    }
}

impl RoundDraft<tachyon_mlx::MlxArray> for ModelDraft<'_> {
    fn context_len(&self) -> usize {
        self.cache.len + *self.pending_rows
    }

    fn propose(&mut self, anchor: u32) -> R<Vec<u32>> {
        self.flush()?;
        let proposal = self.draft.propose(self.model, self.cache, anchor)?;
        *self.confidence = proposal.confidence;
        Ok(proposal.tokens)
    }

    fn append(&mut self, aux: &tachyon_mlx::MlxArray) -> R<()> {
        self.flush()?;
        self.draft.append_context(self.cache, aux)
    }

    fn confidence(&self) -> &[f32] {
        self.confidence
    }

    fn defer(&mut self, aux: &tachyon_mlx::MlxArray) -> R<()> {
        *self.pending_rows += aux.shape()[1];
        self.pending.push(aux.clone());
        Ok(())
    }

    fn propose_sampled(
        &mut self,
        anchor: u32,
        temperature: f32,
        rng: &mut Rng,
    ) -> R<(Vec<u32>, Vec<DraftDist>)> {
        self.flush()?;
        let proposal = self.draft.propose(self.model, self.cache, anchor)?;
        let (tokens, q, confidence) = self.sampling.draw(&proposal, temperature, rng);
        *self.confidence = confidence;
        Ok((tokens, q))
    }
}

/// DFlash 2 rounds over a [`Model`] and its [`Cache`], which the caller owns;
/// this holds the draft and its context.
pub struct DflashRounds {
    draft: Dflash,
    cache: DflashCache,
    capture: Vec<usize>,
    policy: RoundPolicy,
    ready: bool,
    stats: PositionStats,
    last: Option<(Block, usize)>,
    /// A plain step started ahead during a hold ([`PlainAhead`]).
    ahead: Option<PlainAhead>,
    timing: RoundTiming,
    pending: Vec<tachyon_mlx::MlxArray>,
    pending_rows: usize,
    confidence: Vec<f32>,
    /// The request's sampler when it samples (`None`: greedy rounds).
    sampler: Option<HostSampler>,
    sampling: DraftSampling,
    verify: Verify,
}

impl DflashRounds {
    /// Rounds with the policy the environment selects ([`PolicyConfig::from_env`]).
    pub fn new(draft: Dflash) -> Self {
        let cfg = PolicyConfig::from_env(dflash_width(draft.cfg.block));
        Self::with_policy(draft, cfg)
    }

    pub fn with_policy(draft: Dflash, cfg: PolicyConfig) -> Self {
        let mut cfg = cfg;
        cfg.width = cfg.width.clamp(2, draft.cfg.block.max(2));
        let capture = draft.cfg.capture_layers();
        let cache = draft.new_cache();
        Self {
            draft,
            cache,
            capture,
            policy: RoundPolicy::new(cfg),
            ready: false,
            stats: PositionStats::new(1.0),
            last: None,
            ahead: None,
            timing: RoundTiming::default(),
            pending: Vec::new(),
            pending_rows: 0,
            confidence: Vec::new(),
            sampler: None,
            sampling: DraftSampling::from_env(),
            verify: Verify::from_lookup(&|k| std::env::var(k).ok()),
        }
    }

    /// How proposals of sampled requests are drawn.
    pub fn set_draft_sampling(&mut self, sampling: DraftSampling) {
        self.sampling = sampling;
    }

    /// The acceptance rule of sampled rounds.
    pub fn set_verify(&mut self, verify: Verify) {
        self.verify = verify;
    }

    /// Whether the rounds of the request now running sample.
    pub fn sampling(&self) -> bool {
        self.sampler.is_some()
    }

    /// Change the penalties of a sampled request's draws from the next round
    /// on; `false` when the request is greedy.
    pub fn set_penalties(&mut self, presence: f32, frequency: f32) -> bool {
        match &mut self.sampler {
            Some(s) => {
                s.set_penalties(presence, frequency);
                true
            }
            None => false,
        }
    }

    /// The sampler of a sampled request, which stops drafting it.
    pub fn take_sampler(&mut self) -> Option<HostSampler> {
        self.sampler.take()
    }

    /// What the policy did since the last prefill.
    pub fn counters(&self) -> &PolicyCounters {
        self.policy.counters()
    }

    /// Load the draft in `dir` for `model`, in the precision the
    /// environment selects ([`DflashLoad::from_env`]).
    pub fn load(dir: impl AsRef<Path>, model: &Model) -> R<Self> {
        Ok(Self::new(Dflash::load_with(
            dir,
            &model.cfg,
            &DflashLoad::from_env(),
        )?))
    }

    /// Proposals per round (the verification width minus `next`).
    pub fn gamma(&self) -> usize {
        self.policy.config().width - 1
    }

    pub fn set_width(&mut self, width: usize) {
        self.policy.set_width(width, self.draft.cfg.block);
    }

    pub fn stats(&self) -> &PositionStats {
        &self.stats
    }

    pub fn timing(&self) -> RoundTiming {
        self.timing
    }

    pub fn reset_stats(&mut self) {
        self.stats = PositionStats::new(1.0);
        self.timing = RoundTiming::default();
    }

    pub fn ready(&self) -> bool {
        self.ready
    }

    /// The draft's context over the first `at` positions for a prefill that
    /// goes on from the live cache after a request: the rows still deferred
    /// taken in, positions past `at` (verified rows the caller never passed)
    /// dropped. `None` when it does not cover exactly `at` positions.
    pub fn live_context(&mut self, at: usize) -> R<Option<DflashCache>> {
        if !self.pending.is_empty() {
            let rows: Vec<&tachyon_mlx::MlxArray> = self.pending.iter().collect();
            let all = tachyon_mlx::concatenate(&rows, 1)?;
            self.pending.clear();
            self.pending_rows = 0;
            self.draft.append_context(&mut self.cache, &all)?;
        }
        if self.cache.truncate(at).is_err() {
            return Ok(None);
        }
        Ok((self.cache.len == at).then(|| self.cache.clone()))
    }

    /// The draft's context (a cheap clone), for a prefix snapshot taken
    /// between prefill pieces, when it covers the target's positions.
    pub fn context(&self) -> &DflashCache {
        &self.cache
    }

    pub fn stop(&mut self) {
        self.ready = false;
        self.last = None;
        self.ahead = None;
    }

    /// [`Self::stop`] and forget the sampled request.
    fn stop_all(&mut self) {
        self.stop();
        self.sampler = None;
    }

    pub fn into_draft(self) -> Dflash {
        self.draft
    }

    /// Prefill `tokens` into a fresh `cache` in `chunk`-token pieces and the
    /// last token alone (the plain prefill's grid), capturing the draft's
    /// context for every prompt position as each piece finishes. Returns the
    /// first greedy token.
    pub fn prefill(
        &mut self,
        model: &Model,
        cache: &mut Cache,
        tokens: &[u32],
        chunk: usize,
    ) -> R<u32> {
        self.prefill_with(model, cache, tokens, chunk, None)
    }

    /// [`Self::prefill`] for a sampled request: the first token is drawn
    /// with `params`, and the rounds sample until the next prefill.
    pub fn prefill_sampled(
        &mut self,
        model: &Model,
        cache: &mut Cache,
        tokens: &[u32],
        chunk: usize,
        params: &SampleParams,
    ) -> R<u32> {
        self.prefill_with(model, cache, tokens, chunk, Some(params))
    }

    fn prefill_with(
        &mut self,
        model: &Model,
        cache: &mut Cache,
        tokens: &[u32],
        chunk: usize,
        params: Option<&SampleParams>,
    ) -> R<u32> {
        if tokens.is_empty() {
            return Err(Error::InvalidConfig("empty prompt".into()));
        }
        *cache = model.new_cache();
        self.start_prefill(tokens, 0);
        let head_len = tokens.len() - 1;
        let mut at = 0;
        while at < head_len {
            let end = (at + chunk.max(1)).min(head_len);
            self.prefill_piece(model, cache, &tokens[at..end])?;
            at = end;
        }
        let logits = self.prefill_piece(model, cache, &tokens[head_len..])?;
        self.finish_prefill(&logits, params)
    }

    /// Begin a prefill of `tokens` whose target cache already holds the
    /// first `at` of them (a restored prefix snapshot, or 0). The draft's
    /// context starts empty at `at`: its first rounds read only the
    /// positions prefilled from here (its attention reads at most its
    /// window anyway), which costs acceptance, never output.
    pub fn start_prefill(&mut self, tokens: &[u32], at: usize) {
        self.start_prefill_from(tokens, at, None);
    }

    /// [`Self::start_prefill`] with the draft's context as it was when the
    /// restored snapshot was taken (`context`, if it covers exactly `at`
    /// positions): the first rounds see the window before `at` too.
    pub fn start_prefill_from(&mut self, tokens: &[u32], at: usize, context: Option<DflashCache>) {
        self.stop_all();
        self.cache = match context {
            Some(c) if c.len == at => c,
            _ => self.draft.new_cache_at(at),
        };
        self.pending.clear();
        self.pending_rows = 0;
        self.policy.reset(tokens);
    }

    /// One prefill piece: `tokens` through the target with the draft's
    /// layers captured, their rows appended to the draft's context.
    /// Returns the piece's last-row logits `[1, 1, vocab]`.
    pub fn prefill_piece(
        &mut self,
        model: &Model,
        cache: &mut Cache,
        tokens: &[u32],
    ) -> R<tachyon_mlx::MlxArray> {
        let (row, aux) = capture_aux(&self.capture, || model.forward_cached_last(cache, tokens))?;
        self.draft.append_context(&mut self.cache, &aux)?;
        Ok(row)
    }

    /// End a prefill with the last prompt row's `logits`: pick the first
    /// token (greedy, or drawn with `params`, after which the rounds sample
    /// until the next prefill) and arm the rounds.
    pub fn finish_prefill(
        &mut self,
        logits: &tachyon_mlx::MlxArray,
        params: Option<&SampleParams>,
    ) -> R<u32> {
        let first = match params {
            None => {
                self.sampler = None;
                argmax_rows(logits)?[0]
            }
            Some(params) => {
                let mut sampler = HostSampler::new(*params)?;
                let top = device_topk(logits, sampler.params(), None)?.swap_remove(0);
                let first = dist_from_topk(&top, sampler.params()).sample(sampler.rng().uniform());
                sampler.record(&[first]);
                self.sampler = Some(sampler);
                first
            }
        };
        self.ready = true;
        Ok(first)
    }

    /// One round after the caller passed `next` ([`run_round`]).
    pub fn round(&mut self, model: &Model, cache: &mut Cache, next: u32) -> R<Vec<u32>> {
        if !self.ready {
            return Err(Error::InvalidConfig("DFlash round before prefill".into()));
        }
        // A plain step started ahead holds one more position, its row not
        // yet with the draft.
        let ahead = usize::from(self.ahead.is_some());
        if self.cache.len + self.pending_rows + ahead != cache.len {
            return Err(Error::InvalidConfig(format!(
                "draft context covers {} positions, the cache {}",
                self.cache.len + self.pending_rows + ahead,
                cache.len
            )));
        }
        let mut target = ModelTarget {
            model,
            cache,
            capture: &self.capture,
            last: &mut self.last,
            ahead: &mut self.ahead,
        };
        let mut draft = ModelDraft {
            draft: &self.draft,
            model,
            cache: &mut self.cache,
            pending: &mut self.pending,
            pending_rows: &mut self.pending_rows,
            confidence: &mut self.confidence,
            sampling: self.sampling,
        };
        if let Some(sampler) = &mut self.sampler {
            return run_sampled_round(
                &mut self.policy,
                &mut target,
                &mut draft,
                sampler,
                self.verify,
                next,
                &mut self.stats,
                &mut self.timing,
            );
        }
        run_round_with(
            &mut self.policy,
            &mut target,
            &mut draft,
            next,
            &mut self.stats,
            &mut self.timing,
        )
    }

    /// Shorten the main cache to the first `keep` positions of the last
    /// round and stop drafting until the next [`Self::prefill`].
    pub fn settle(&mut self, model: &Model, cache: &mut Cache, keep: usize) -> R<()> {
        self.ready = false;
        if let Some(a) = self.ahead.take() {
            cache.rollback(a.before);
        }
        if let Some((block, held)) = self.last.take()
            && keep < held
        {
            block.keep(model, cache, keep, held)?;
        }
        Ok(())
    }
}

/// The draft source of speculative rounds.
pub enum Drafter {
    Mtp(MtpRounds),
    Dflash(Box<DflashRounds>),
}

impl Drafter {
    pub fn prefill(
        &mut self,
        model: &Model,
        cache: &mut Cache,
        tokens: &[u32],
        chunk: usize,
    ) -> R<u32> {
        match self {
            Self::Mtp(r) => r.prefill(model, cache, tokens, chunk),
            Self::Dflash(r) => r.prefill(model, cache, tokens, chunk),
        }
    }

    /// [`DflashRounds::prefill_sampled`]; MTP rounds do not sample.
    pub fn prefill_sampled(
        &mut self,
        model: &Model,
        cache: &mut Cache,
        tokens: &[u32],
        chunk: usize,
        params: &SampleParams,
    ) -> R<u32> {
        match self {
            Self::Mtp(_) => Err(Error::InvalidConfig("MTP rounds do not sample".into())),
            Self::Dflash(r) => r.prefill_sampled(model, cache, tokens, chunk, params),
        }
    }

    /// Whether these rounds can draft a request sampled with `params`.
    pub fn samples(&self, params: &SampleParams) -> bool {
        matches!(self, Self::Dflash(_)) && crate::spec_sample::drafting_supported(params)
    }

    /// See [`DflashRounds::set_penalties`].
    pub fn set_penalties(&mut self, presence: f32, frequency: f32) -> bool {
        match self {
            Self::Mtp(_) => false,
            Self::Dflash(r) => r.set_penalties(presence, frequency),
        }
    }

    /// See [`DflashRounds::take_sampler`].
    pub fn take_sampler(&mut self) -> Option<HostSampler> {
        match self {
            Self::Mtp(_) => None,
            Self::Dflash(r) => r.take_sampler(),
        }
    }

    pub fn round(&mut self, model: &Model, cache: &mut Cache, next: u32) -> R<Vec<u32>> {
        match self {
            Self::Mtp(r) => r.round(model, cache, next),
            Self::Dflash(r) => r.round(model, cache, next),
        }
    }

    pub fn settle(&mut self, model: &Model, cache: &mut Cache, keep: usize) -> R<()> {
        match self {
            Self::Mtp(r) => r.settle(model, cache, keep),
            Self::Dflash(r) => r.settle(model, cache, keep),
        }
    }

    pub fn stop(&mut self) {
        match self {
            Self::Mtp(r) => r.stop(),
            Self::Dflash(r) => r.stop_all(),
        }
    }

    pub fn stats(&self) -> &PositionStats {
        match self {
            Self::Mtp(r) => r.stats(),
            Self::Dflash(r) => r.stats(),
        }
    }

    pub fn timing(&self) -> RoundTiming {
        match self {
            Self::Mtp(r) => r.timing(),
            Self::Dflash(r) => r.timing(),
        }
    }

    pub fn gamma(&self) -> usize {
        match self {
            Self::Mtp(r) => r.gamma(),
            Self::Dflash(r) => r.gamma(),
        }
    }

    pub fn reset_stats(&mut self) {
        match self {
            Self::Mtp(r) => r.reset_stats(),
            Self::Dflash(r) => r.reset_stats(),
        }
    }

    /// The round policy's counters, for a DFlash drafter.
    pub fn counters(&self) -> Option<&PolicyCounters> {
        match self {
            Self::Mtp(_) => None,
            Self::Dflash(r) => Some(r.counters()),
        }
    }

    /// The MTP head, for an MTP drafter.
    pub fn into_mtp(self) -> Option<Mtp> {
        match self {
            Self::Mtp(r) => Some(r.into_mtp()),
            Self::Dflash(_) => None,
        }
    }

    /// The DFlash draft, for a DFlash drafter.
    pub fn into_dflash(self) -> Option<Dflash> {
        match self {
            Self::Mtp(_) => None,
            Self::Dflash(r) => Some(r.into_draft()),
        }
    }
}

#[cfg(test)]
mod sampled_tests;
#[cfg(test)]
mod tests;
