package me.getjump.tachyon

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Typeface
import android.os.SystemClock
import android.view.View
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.min

/**
 * Tachy itself, drawn as its board in Claude Design (on the tachyon design system): a
 * photon-white body in a graphite ring, a cherenkov wedge tail, eyes with catchlights. Each
 * [State] is what the agent does right now, so a glance at the bubble says it. Coordinates are
 * the design's 256-unit box; motion follows its keyframes, smooth and never bouncy.
 */
class TachyView(context: Context) : View(context) {
  enum class State { IDLE, LISTENING, THINKING, WORKING, SPEAKING, ASKING, DONE, SLEEPING }

  var state = State.IDLE
    set(v) {
      if (field == v) return
      field = v
      contentDescription = "Tachy, " + v.name.lowercase()
      invalidate()
    }

  /** Tachy does not read its answers aloud. */
  var muted = false
    set(v) {
      field = v
      invalidate()
    }

  /** An answer came while the panel was closed. */
  var news = false
    set(v) {
      field = v
      invalidate()
    }

  /** How loud the user speaks while Tachy listens, 0 to 1: the rings follow it. */
  var level = 0f

  /**
   * The voice's loudness while it is heard (TachyVoice.Ear.mouth): the mouth opens with it and
   * moves only then; negative for the phone's own voice, which moves it at its own pace.
   */
  var voiceLevel = 0f
    set(v) {
      field = v
      if (v > 0.04f) voicedUntil = SystemClock.uptimeMillis() + 250
      invalidate()
    }
  private var voicedUntil = 0L

  private val start = SystemClock.uptimeMillis()
  private val ink = Color.parseColor("#0b0e13")
  private val photon = Color.parseColor("#e9fbff")
  private val cherenkov = Color.parseColor("#2fc4f2")

  private fun fill(c: Int) = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = c }
  private fun stroke(c: Int, w: Float) = Paint(Paint.ANTI_ALIAS_FLAG).apply {
    color = c
    style = Paint.Style.STROKE
    strokeWidth = w
    strokeCap = Paint.Cap.ROUND
    strokeJoin = Paint.Join.ROUND
  }

  private val inkFill = fill(ink)
  private val photonFill = fill(photon)
  private val cyanFill = fill(cherenkov)
  private val white = fill(Color.WHITE)
  private val cheek = fill(cherenkov).apply { alpha = 89 }
  private val shadow = fill(Color.argb(60, 0, 0, 0))
  private val ring = stroke(cherenkov, 2f)
  private val wave = stroke(cherenkov, 3f)
  private val mouth = stroke(ink, 3.5f)
  private val happy = stroke(ink, 4.5f)
  private val shut = stroke(ink, 4f)
  private val askRing = stroke(ink, 4f)
  private val dot = fill(Color.parseColor("#f25f6b"))
  private val badge = fill(Color.parseColor("#1d232d"))
  private val badgeRing = stroke(ink, 4f)
  private val speaker = fill(Color.parseColor("#a3acb9"))
  private val cross = stroke(Color.parseColor("#f2a93b"), 3f)
  private val glyph = Paint(Paint.ANTI_ALIAS_FLAG).apply {
    typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
    textAlign = Paint.Align.CENTER
  }

  private val tail = Path().apply {
    moveTo(108f, 90f)
    lineTo(30f, 112f)
    // The design's A9 9 0 0 0 32 130: the wedge's rounded tip, around (31, 121).
    arcTo(RectF(22f, 112f, 40f, 130f), 263.7f, -180f)
    lineTo(108f, 148f)
    close()
  }
  private val star = Path().apply {
    moveTo(176f, 66f); lineTo(179f, 75f); lineTo(188f, 78f); lineTo(179f, 81f)
    lineTo(176f, 90f); lineTo(173f, 81f); lineTo(164f, 78f); lineTo(173f, 75f); close()
  }
  private val smile = Path().apply { moveTo(120f, 134f); quadTo(128f, 141f, 136f, 134f) }
  private val happyEyes = Path().apply {
    moveTo(101f, 115f); quadTo(110f, 102f, 119f, 115f)
    moveTo(137f, 115f); quadTo(146f, 102f, 155f, 115f)
  }
  private val shutEyes = Path().apply {
    moveTo(101f, 113f); quadTo(110f, 120f, 119f, 113f)
    moveTo(137f, 113f); quadTo(146f, 120f, 155f, 113f)
  }
  private val waveNear = Path().apply { moveTo(196f, 104f); quadTo(206f, 118f, 196f, 132f) }
  private val waveFar = Path().apply { moveTo(206f, 96f); quadTo(220f, 118f, 206f, 140f) }
  private val speakerShape = Path().apply {
    moveTo(167f, 162f); lineTo(173f, 162f); lineTo(180f, 156f); lineTo(180f, 178f)
    lineTo(173f, 172f); lineTo(167f, 172f); close()
  }
  private val oval = RectF()

  /** 0 at the start of a period, 1 at its middle, smooth both ways: CSS ease-in-out, alternate. */
  private fun swing(t: Float, period: Float): Float = (1f - cos(2f * PI.toFloat() * ((t / period) % 1f))) / 2f

  private fun ease(p: Float): Float = (1f - cos(PI.toFloat() * p.coerceIn(0f, 1f))) / 2f

  /** CSS ease-out for the rings and waves that spread and fade. */
  private fun out(p: Float): Float = 1f - (1f - p) * (1f - p)

  /** A phase from 0 to 1 that repeats every `period`, started `delay` late. */
  private fun phase(t: Float, period: Float, delay: Float = 0f): Float {
    val p = ((t - delay) / period) % 1f
    return if (p < 0f) p + 1f else p
  }

  /** The design's "look" keyframes: rest, a glance left, a glance right. */
  private fun look(p: Float): Pair<Float, Float> {
    fun mix(a: Pair<Float, Float>, b: Pair<Float, Float>, k: Float) =
      (a.first + (b.first - a.first) * ease(k)) to (a.second + (b.second - a.second) * ease(k))
    val rest = 0f to 0f
    val left = -5f to 1f
    val right = 5f to -1f
    return when {
      p < 0.30f -> rest
      p < 0.40f -> mix(rest, left, (p - 0.30f) / 0.10f)
      p < 0.58f -> left
      p < 0.68f -> mix(left, right, (p - 0.58f) / 0.10f)
      p < 0.88f -> right
      else -> mix(right, rest, (p - 0.88f) / 0.12f)
    }
  }

  override fun onDraw(c: Canvas) {
    val t = (SystemClock.uptimeMillis() - start).toFloat()
    val s = state
    val k = min(width, height) / 216f
    c.save()
    // The creature and what moves around it fit x 16..232, y 14..230 of the design's box.
    c.scale(k, k)
    c.translate(-16f, -14f)

    oval.set(84f, 186f, 172f, 198f)
    c.drawOval(oval, shadow)

    if (s == State.LISTENING) {
      for (d in floatArrayOf(0f, 600f, 1200f)) {
        val p = out(phase(t, 1800f, d))
        ring.alpha = (230 * (1f - p) * (0.6f + 0.4f * level)).toInt().coerceIn(0, 255)
        c.drawCircle(128f, 118f, 72f * (0.82f + 0.46f * p) * (1f + 0.12f * level), ring)
      }
    }

    // The whole creature: floats, dashes while it works, leans with a question, hops when done.
    c.save()
    when (s) {
      State.WORKING -> c.translate(3f * swing(t, 900f), 0f)
      State.ASKING -> c.rotate(12f, 128f, 118f)
      State.DONE -> {
        val p = phase(t, 1800f)
        c.translate(
          0f,
          when {
            p < 0.20f -> -14f * ease(p / 0.20f)
            p < 0.45f -> -14f * (1f - ease((p - 0.20f) / 0.25f))
            else -> 0f
          }
        )
      }
      State.SLEEPING -> {}
      else -> c.translate(0f, -4f * swing(t, 3200f))
    }
    val dim = if (s == State.SLEEPING) 209 else 255

    c.save()
    c.rotate(
      when (s) {
        State.LISTENING -> -14f
        State.SLEEPING -> 16f
        State.WORKING -> 360f * phase(t, 1100f)
        else -> -5f + 10f * swing(t, 5600f)
      },
      128f, 118f
    )
    cyanFill.alpha = dim
    c.drawPath(tail, cyanFill)
    c.restore()

    // The body breathes from its foot.
    c.save()
    val b = swing(t, if (s == State.SLEEPING) 6000f else 3200f)
    c.scale(1f + 0.035f * b, 1f - 0.03f * b, 128f, 179f)
    c.drawCircle(128f, 118f, 61f, inkFill)
    photonFill.alpha = dim
    c.drawCircle(128f, 118f, 54f, photonFill)

    c.save()
    if (s == State.DONE) {
      val tw = swing(t, 1800f)
      c.rotate(45f * tw, 176f, 78f)
      c.scale(1f + 0.7f * tw, 1f + 0.7f * tw, 176f, 78f)
    }
    cyanFill.alpha = 255
    c.drawPath(star, cyanFill)
    c.restore()

    oval.set(89f, 129f, 107f, 139f)
    c.drawOval(oval, cheek)
    oval.set(149f, 129f, 167f, 139f)
    c.drawOval(oval, cheek)

    // Eyes: they look about, open wide to listen, glance up to think.
    c.save()
    when (s) {
      State.LISTENING -> {
        c.translate(0f, -2f)
        c.scale(1.14f, 1.14f, 128f, 112f)
      }
      State.THINKING -> c.translate(5f, -6f)
      else -> {
        val (lx, ly) = look(phase(t, 7000f))
        c.translate(lx, ly)
      }
    }
    when (s) {
      State.DONE -> c.drawPath(happyEyes, happy)
      State.SLEEPING -> c.drawPath(shutEyes, shut)
      else -> {
        val p = phase(t, 4600f)
        val open = when {
          s == State.WORKING -> 0.5f
          p < 0.94f -> 1f
          p < 0.97f -> 1f - 0.92f * (p - 0.94f) / 0.03f
          else -> 0.08f + 0.92f * (p - 0.97f) / 0.03f
        }
        c.save()
        c.scale(1f, open, 128f, 112f)
        oval.set(101.5f, 101f, 118.5f, 123f)
        c.drawOval(oval, inkFill)
        oval.set(137.5f, 101f, 154.5f, 123f)
        c.drawOval(oval, inkFill)
        c.drawCircle(113f, 106f, 3.2f, white)
        c.drawCircle(149f, 106f, 3.2f, white)
        c.restore()
      }
    }
    c.restore()

    val v = voiceLevel
    val voiced = s == State.SPEAKING && (v < 0f || SystemClock.uptimeMillis() < voicedUntil)
    if (voiced) {
      val m = if (v < 0f) 0.25f + 0.75f * swing(t, 440f) else 0.15f + 0.85f * v.coerceIn(0f, 1f)
      oval.set(121f, 137f - 6f * m, 135f, 137f + 6f * m)
      c.drawOval(oval, inkFill)
      for ((path, d) in listOf(waveNear to 0f, waveFar to 400f)) {
        val p = out(phase(t, 1300f, d))
        wave.alpha = (230 * (1f - p)).toInt()
        c.save()
        c.translate(8f * p, 0f)
        c.drawPath(path, wave)
        c.restore()
      }
    } else {
      c.drawPath(smile, mouth)
    }
    c.restore()

    if (s == State.THINKING) {
      c.save()
      c.rotate(360f * phase(t, 1600f), 128f, 118f)
      cyanFill.alpha = 255
      c.drawCircle(128f, 40f, 5f, cyanFill)
      cyanFill.alpha = 128
      c.drawCircle(116f, 42f, 3f, cyanFill)
      cyanFill.alpha = 64
      c.drawCircle(106f, 46f, 2f, cyanFill)
      c.restore()
    }

    if (s == State.ASKING) {
      c.save()
      c.translate(0f, -4f * swing(t, 1600f))
      photonFill.alpha = 255
      c.drawCircle(190f, 52f, 17f, photonFill)
      c.drawCircle(190f, 52f, 17f, askRing)
      glyph.color = ink
      glyph.textSize = 22f
      c.drawText("?", 190f, 60f, glyph)
      c.restore()
    }

    if (s == State.SLEEPING) {
      glyph.color = cherenkov
      for (z in ZZ) {
        val p = phase(t, 2600f, z[3])
        glyph.textSize = z[2]
        glyph.alpha = (255 * if (p < 0.3f) p / 0.3f else 1f - (p - 0.3f) / 0.7f).toInt()
        c.drawText("z", z[0] + 12f * p, z[1] - 26f * p, glyph)
      }
      glyph.alpha = 255
    }
    c.restore()

    if (muted) {
      c.drawCircle(178f, 168f, 22f, badge)
      c.drawCircle(178f, 168f, 22f, badgeRing)
      c.drawPath(speakerShape, speaker)
      c.drawLine(185f, 161f, 194f, 174f, cross)
      c.drawLine(194f, 161f, 185f, 174f, cross)
    }
    if (news) {
      c.drawCircle(184f, 62f, 13f, inkFill)
      c.drawCircle(184f, 62f, 10f, dot)
    }
    c.restore()

    // Smooth while something happens, slower at rest; nothing when not on screen.
    if (isAttachedToWindow) {
      postInvalidateDelayed(
        when (s) {
          State.SLEEPING -> 120L
          State.IDLE -> 50L
          else -> 33L
        }
      )
    }
  }

  private companion object {
    /** The sleeping z's: x, y, size and delay, as the design has them. */
    val ZZ = arrayOf(floatArrayOf(178f, 70f, 18f, 0f), floatArrayOf(194f, 52f, 13f, 1200f))
  }
}
