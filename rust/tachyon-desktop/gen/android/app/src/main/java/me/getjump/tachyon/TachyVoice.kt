package me.getjump.tachyon

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import java.util.Locale

/**
 * Tachy's ears and voice. Ears: the phone's speech recognizer, on the phone itself where it has
 * the language, else the phone's speech service. Voice: the phone's text-to-speech, which reads
 * an answer sentence by sentence while it is still being written. Everything runs on [main].
 */
class TachyVoice(private val ctx: Context, private val main: Handler, private val to: Ear) {
  interface Ear {
    fun listening(on: Boolean)
    fun loudness(level: Float)
    fun heard(partial: String)
    fun said(text: String)
    fun failed(why: String)
    fun speaking(on: Boolean)
  }

  companion object {
    const val NO_MIC = "Tachy needs the microphone: allow it on the app's setup page."

    // API 31's codes for an on-device recognizer without the language.
    private const val LANGUAGE_NOT_SUPPORTED = 12
    private const val LANGUAGE_UNAVAILABLE = 13
  }

  // --- ears ---

  private var recognizer: SpeechRecognizer? = null
  var listening = false
    private set

  fun mayListen(): Boolean =
    ctx.checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED

  /** Starts listening; the words come to [Ear.said] once the user stops talking or [stop] is called. */
  fun listen() {
    if (!mayListen()) return to.failed(NO_MIC)
    hush()
    val onDevice = Build.VERSION.SDK_INT >= 31 && SpeechRecognizer.isOnDeviceRecognitionAvailable(ctx)
    start(onDevice)
  }

  /** Ends listening: what was said so far is the message. */
  fun stop() {
    recognizer?.stopListening()
  }

  /** Ends listening and drops what was heard. */
  fun cancel() {
    recognizer?.cancel()
    done()
  }

  private fun start(onDevice: Boolean) {
    if (!onDevice && !SpeechRecognizer.isRecognitionAvailable(ctx)) {
      return to.failed("This phone has no speech recognition.")
    }
    recognizer?.destroy()
    val r = if (onDevice && Build.VERSION.SDK_INT >= 31) {
      SpeechRecognizer.createOnDeviceSpeechRecognizer(ctx)
    } else {
      SpeechRecognizer.createSpeechRecognizer(ctx)
    }
    recognizer = r
    r.setRecognitionListener(object : RecognitionListener {
      // A recognizer replaced by another may still call back: only the current one counts.
      private fun mine() = recognizer === r

      override fun onReadyForSpeech(params: Bundle?) {
        if (!mine()) return
        listening = true
        to.listening(true)
      }

      override fun onBeginningOfSpeech() {}

      override fun onRmsChanged(rmsdB: Float) {
        if (mine()) to.loudness(((rmsdB + 2f) / 12f).coerceIn(0f, 1f))
      }

      override fun onBufferReceived(buffer: ByteArray?) {}

      override fun onEndOfSpeech() {}

      override fun onError(error: Int) {
        if (!mine()) return
        done()
        if (onDevice && (error == LANGUAGE_NOT_SUPPORTED || error == LANGUAGE_UNAVAILABLE)) {
          return start(false)
        }
        to.failed(
          when (error) {
            SpeechRecognizer.ERROR_NO_MATCH, SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> "Didn't catch that."
            SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> NO_MIC
            SpeechRecognizer.ERROR_NETWORK, SpeechRecognizer.ERROR_NETWORK_TIMEOUT ->
              "Speech recognition needs the network for this language."
            SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> "The speech recognizer is busy; try again."
            else -> "Speech recognition failed ($error)."
          }
        )
      }

      override fun onResults(results: Bundle?) {
        if (!mine()) return
        val text = first(results)
        done()
        if (text.isBlank()) to.failed("Didn't catch that.") else to.said(text)
      }

      override fun onPartialResults(partialResults: Bundle?) {
        if (mine()) first(partialResults).takeIf { it.isNotBlank() }?.let { to.heard(it) }
      }

      override fun onEvent(eventType: Int, params: Bundle?) {}
    })
    r.startListening(
      Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH)
        .putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
        .putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
        .putExtra(RecognizerIntent.EXTRA_CALLING_PACKAGE, ctx.packageName)
    )
  }

  private fun first(b: Bundle?): String =
    b?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull().orEmpty()

  private fun done() {
    recognizer?.destroy()
    recognizer = null
    if (listening) {
      listening = false
      to.listening(false)
    }
    to.loudness(0f)
  }

  // --- voice ---

  private var tts: TextToSpeech? = null
  private var ready = false
  private val queue = ArrayDeque<String>()
  private var pending = 0
  private var locale: Locale? = null

  /** The exchange being read aloud, and how much of its answer has been. */
  private var exchange: String? = null
  private var spoken = 0

  var muted = false
    set(v) {
      field = v
      if (v) hush()
    }

  /**
   * Reads the new part of [answer] to the question [user]: whole sentences while it is being
   * written, the rest once [finished]. A new question stops the old answer.
   */
  fun along(user: String, answer: String, finished: Boolean) {
    if (user != exchange) {
      if (exchange != null) hush()
      exchange = user
      spoken = 0
    }
    if (answer.length < spoken) spoken = 0
    // Muted, it keeps its place: unmuted, it goes on from what is new.
    if (muted) {
      spoken = answer.length
      return
    }
    val end = if (finished) answer.length else sentences(answer, spoken)
    if (end <= spoken) return
    val part = speakable(answer.substring(spoken, end))
    spoken = end
    if (part.isNotEmpty()) say(part)
  }

  /** Takes [answer] as already read: for the answer shown again when the bubble comes back. */
  fun heardAlready(user: String, answer: String) {
    exchange = user
    spoken = answer.length
  }

  /** Stops reading. */
  fun hush() {
    queue.clear()
    tts?.stop()
    if (pending > 0) {
      pending = 0
      to.speaking(false)
    }
  }

  /**
   * Where the last whole sentence after [from] ends, or [from] when none has yet. A stop counts
   * once a space follows it: "3." or "e.g." at the very end may still go on.
   */
  private fun sentences(s: String, from: Int): Int {
    var end = from
    for (i in from until s.length) {
      val ch = s[i]
      val next = s.getOrNull(i + 1)
      if (ch == '\n' || (ch in ".!?…" && next != null && next.isWhitespace())) end = i + 1
    }
    return end
  }

  /** What is said of written text: no code, links or markup. */
  private fun speakable(s: String): String = s
    .replace(Regex("```[\\s\\S]*?(```|$)"), " ")
    .replace(Regex("\\[([^\\]]*)]\\([^)]*\\)"), "$1")
    .replace(Regex("https?://\\S+"), " ")
    .replace(Regex("[*_`#>|~]"), "")
    .replace(Regex("\\s+"), " ")
    .trim()

  private fun say(text: String) {
    val t = tts
    if (t == null) {
      queue.addLast(text)
      tts = TextToSpeech(ctx.applicationContext) { code ->
        main.post {
          ready = code == TextToSpeech.SUCCESS
          val engine = tts
          if (ready && engine != null) {
            engine.setOnUtteranceProgressListener(progress)
            while (queue.isNotEmpty()) speak(engine, queue.removeFirst())
          } else {
            queue.clear()
            to.failed("The phone has no speech engine to read answers.")
          }
        }
      }
      return
    }
    if (ready) speak(t, text) else queue.addLast(text)
  }

  private fun speak(t: TextToSpeech, text: String) {
    // Cyrillic is read in Russian; the rest in the phone's language.
    val want = if (text.any { it in 'Ѐ'..'ӿ' }) Locale.forLanguageTag("ru") else Locale.getDefault()
    if (want != locale) {
      val r = t.setLanguage(want)
      locale = if (r == TextToSpeech.LANG_MISSING_DATA || r == TextToSpeech.LANG_NOT_SUPPORTED) {
        t.setLanguage(Locale.getDefault())
        Locale.getDefault()
      } else {
        want
      }
    }
    if (t.speak(text, TextToSpeech.QUEUE_ADD, null, "tachy-${System.nanoTime()}") == TextToSpeech.SUCCESS) {
      if (pending++ == 0) to.speaking(true)
    }
  }

  private val progress = object : UtteranceProgressListener() {
    override fun onStart(utteranceId: String?) {}

    override fun onDone(utteranceId: String?) {
      main.post { finished() }
    }

    @Deprecated("The engine's older form of onError")
    override fun onError(utteranceId: String?) {
      main.post { finished() }
    }

    override fun onError(utteranceId: String?, errorCode: Int) {
      main.post { finished() }
    }
  }

  private fun finished() {
    if (pending == 0) return
    if (--pending == 0) to.speaking(false)
  }

  fun close() {
    cancel()
    hush()
    tts?.shutdown()
    tts = null
    ready = false
  }
}
