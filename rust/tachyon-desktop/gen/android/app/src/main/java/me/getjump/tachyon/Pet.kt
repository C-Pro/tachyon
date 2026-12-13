package me.getjump.tachyon

import android.os.Handler
import android.os.Looper
import app.tauri.plugin.Invoke
import app.tauri.plugin.JSObject
import org.json.JSONObject

/**
 * Between Tachy's bubble ([TachyService]) and the app's side of it (`src/pet.rs`): what
 * the user says waits here until `petNext` takes it, and `petShow` paints the bubble.
 */
object Pet {
  private val main = Handler(Looper.getMainLooper())
  private val inbox = ArrayDeque<JSObject>()
  private var waiting: Invoke? = null

  /** What the bubble showed last, for a bubble that comes back. */
  @Volatile var last: JSONObject = JSONObject()

  /** Answers with the next thing the user said, or after 25 s with nothing. */
  @Synchronized
  fun next(invoke: Invoke) {
    val ev = inbox.removeFirstOrNull()
    if (ev != null) {
      invoke.resolve(ev)
      return
    }
    waiting?.resolve(idle())
    waiting = invoke
    main.postDelayed({ expire(invoke) }, 25_000)
  }

  @Synchronized
  private fun expire(invoke: Invoke) {
    if (waiting === invoke) {
      waiting = null
      invoke.resolve(idle())
    }
  }

  @Synchronized
  fun send(kind: String, fill: JSObject.() -> Unit = {}) {
    val ev = JSObject()
    ev.put("kind", kind)
    ev.fill()
    val w = waiting
    if (w != null) {
      waiting = null
      w.resolve(ev)
    } else {
      inbox.addLast(ev)
    }
  }

  fun show(view: JSONObject) {
    last = view
    main.post { TachyService.instance?.paint(view) }
  }

  /** The panel's choices: the phone's models and how long it thinks. */
  fun choices(view: JSONObject) {
    main.post { TachyService.instance?.choicesFrom(view) }
  }

  private fun idle(): JSObject {
    val o = JSObject()
    o.put("kind", "idle")
    return o
  }
}

/** A string field, with JSON null and a missing key both empty (`optString` gives "null"). */
fun JSONObject.text(key: String): String = if (isNull(key)) "" else optString(key)
