package me.getjump.tachyon

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.content.Intent
import android.graphics.Color
import android.graphics.Path
import android.graphics.PixelFormat
import android.graphics.Rect
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.text.InputType
import android.text.TextUtils
import android.util.TypedValue
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import android.view.WindowManager
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import android.view.accessibility.AccessibilityWindowInfo
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import app.tauri.plugin.JSObject
import org.json.JSONObject
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.hypot
import kotlin.math.roundToInt

/**
 * Tachy: a bubble over the other apps to talk to the phone's agent (`src/pet.rs`), and the
 * agent's eyes and hands there. An accessibility service, so one switch in the phone's
 * settings gives it a window over every app, the text of the screen, and taps.
 */
class TachyService : AccessibilityService() {
  companion object {
    @Volatile var instance: TachyService? = null
    const val OFF = "Tachy is off: turn it on in the phone's Settings, Accessibility, Tachy."
  }

  private val main = Handler(Looper.getMainLooper())
  private val worker = Executors.newSingleThreadExecutor()
  private lateinit var wm: WindowManager

  private lateinit var bubble: TachyView
  private lateinit var bubbleAt: WindowManager.LayoutParams
  private lateinit var panel: LinearLayout
  private lateinit var panelAt: WindowManager.LayoutParams
  private lateinit var said: TextView
  private lateinit var reply: TextView
  private lateinit var status: TextView
  private lateinit var scroll: ScrollView
  private lateinit var askBox: LinearLayout
  private lateinit var askTitle: TextView
  private lateinit var askButtons: LinearLayout
  private lateinit var input: EditText
  private lateinit var send: TextView
  private var shown = false
  private var open = false
  private var busy = false

  /** The elements of the last screen read, numbered from 1. */
  private val elements = mutableListOf<AccessibilityNodeInfo>()

  override fun onServiceConnected() {
    instance = this
    wm = getSystemService(WINDOW_SERVICE) as WindowManager
    build()
    wake()
    paint(Pet.last)
  }

  override fun onAccessibilityEvent(event: AccessibilityEvent?) {}

  override fun onInterrupt() {}

  override fun onUnbind(intent: Intent?): Boolean {
    gone()
    return super.onUnbind(intent)
  }

  override fun onDestroy() {
    gone()
    worker.shutdownNow()
    super.onDestroy()
  }

  private fun gone() {
    if (instance === this) instance = null
    if (open) runCatching { wm.removeView(panel) }
    if (shown) runCatching { wm.removeView(bubble) }
    open = false
    shown = false
  }

  // --- the bubble and its panel ---

  private fun dp(v: Int): Int = (v * resources.displayMetrics.density).roundToInt()

  private fun screenSize(): Pair<Int, Int> {
    if (Build.VERSION.SDK_INT >= 30) {
      val b = wm.currentWindowMetrics.bounds
      return b.width() to b.height()
    }
    val m = resources.displayMetrics
    return m.widthPixels to m.heightPixels
  }

  private fun layer(w: Int, h: Int, focusable: Boolean) = WindowManager.LayoutParams(
    w, h,
    WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
    (if (focusable) 0 else WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE) or
      WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL or
      WindowManager.LayoutParams.FLAG_WATCH_OUTSIDE_TOUCH or
      WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
    PixelFormat.TRANSLUCENT
  ).apply { gravity = Gravity.TOP or Gravity.START }

  private fun rounded(color: String, radius: Int, stroke: String? = null) = GradientDrawable().apply {
    setColor(Color.parseColor(color))
    cornerRadius = dp(radius).toFloat()
    if (stroke != null) setStroke(dp(1), Color.parseColor(stroke))
  }

  private fun label(text: String, sp: Float, color: String, bold: Boolean = false) = TextView(this).apply {
    this.text = text
    setTextSize(TypedValue.COMPLEX_UNIT_SP, sp)
    setTextColor(Color.parseColor(color))
    if (bold) typeface = Typeface.DEFAULT_BOLD
  }

  private fun button(text: String, fill: String, ink: String, onTap: () -> Unit) =
    label(text, 14f, ink, true).apply {
      background = rounded(fill, 16)
      setPadding(dp(14), dp(8), dp(14), dp(8))
      gravity = Gravity.CENTER
      setOnClickListener { onTap() }
    }

  private fun build() {
    val (w, h) = screenSize()
    val size = dp(64)
    bubble = TachyView(this)
    bubbleAt = layer(size, size, false).apply {
      x = w - size - dp(6)
      y = (h * 0.62).toInt()
    }
    bubble.contentDescription = "Tachy"
    bubble.setOnTouchListener(Drag())

    said = label("", 13f, "#8b93a1").apply { maxLines = 3; ellipsize = TextUtils.TruncateAt.END }
    reply = label("", 15f, "#e4e7ec").apply { setLineSpacing(0f, 1.15f) }
    status = label("", 12f, "#8b93a1").apply {
      maxLines = 1
      ellipsize = TextUtils.TruncateAt.END
    }
    val text = LinearLayout(this).apply {
      orientation = LinearLayout.VERTICAL
      addView(said)
      addView(reply, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(6) })
    }
    scroll = object : ScrollView(this) {
      override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        super.onMeasure(widthMeasureSpec, MeasureSpec.makeMeasureSpec(dp(280), MeasureSpec.AT_MOST))
      }
    }.apply { addView(text) }

    val head = LinearLayout(this).apply {
      orientation = LinearLayout.HORIZONTAL
      gravity = Gravity.CENTER_VERTICAL
      addView(label("Tachy", 16f, "#e4e7ec", true))
      addView(status, LinearLayout.LayoutParams(0, -2, 1f).apply { marginStart = dp(10) })
      addView(button("New", "#2a313c", "#e4e7ec") { fresh() })
      addView(button("Hide", "#2a313c", "#e4e7ec") { hide() }, LinearLayout.LayoutParams(-2, -2).apply { marginStart = dp(6) })
    }

    askTitle = label("", 14f, "#e4e7ec")
    askButtons = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
    askBox = LinearLayout(this).apply {
      orientation = LinearLayout.VERTICAL
      background = rounded("#0b0e13", 14, "#2fc4f2")
      setPadding(dp(12), dp(10), dp(12), dp(10))
      visibility = View.GONE
      addView(askTitle)
      addView(askButtons, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(8) })
    }

    input = EditText(this).apply {
      hint = "Ask Tachy"
      setHintTextColor(Color.parseColor("#5d6573"))
      setTextColor(Color.parseColor("#e4e7ec"))
      setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
      background = rounded("#0b0e13", 18, "#2a313c")
      setPadding(dp(14), dp(10), dp(14), dp(10))
      inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_CAP_SENTENCES or InputType.TYPE_TEXT_FLAG_MULTI_LINE
      maxLines = 4
      imeOptions = EditorInfo.IME_ACTION_SEND
      setOnEditorActionListener { _, id, _ ->
        if (id == EditorInfo.IME_ACTION_SEND) {
          submit()
          true
        } else {
          false
        }
      }
      // The panel takes the keyboard only while the user types in it.
      setOnTouchListener { _, e ->
        if (e.actionMasked == MotionEvent.ACTION_DOWN) focus(true)
        false
      }
    }
    send = button("Send", "#2fc4f2", "#0b0e13") { submit() }
    val row = LinearLayout(this).apply {
      orientation = LinearLayout.HORIZONTAL
      gravity = Gravity.BOTTOM
      addView(input, LinearLayout.LayoutParams(0, -2, 1f))
      addView(send, LinearLayout.LayoutParams(-2, -2).apply { marginStart = dp(8) })
    }

    panel = object : LinearLayout(this) {
      override fun dispatchTouchEvent(e: MotionEvent): Boolean {
        if (e.actionMasked == MotionEvent.ACTION_OUTSIDE) {
          focus(false)
          return true
        }
        return super.dispatchTouchEvent(e)
      }
    }.apply {
      orientation = LinearLayout.VERTICAL
      background = rounded("#171c24", 22, "#2a313c")
      elevation = dp(8).toFloat()
      setPadding(dp(14), dp(12), dp(14), dp(14))
      addView(head)
      addView(scroll, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(10) })
      addView(askBox, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(10) })
      addView(row, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(10) })
    }
    // At the top, under the status bar: clear of the keyboard, which comes up from below.
    panelAt = layer(minOf(w - dp(20), dp(420)), WindowManager.LayoutParams.WRAP_CONTENT, false).apply {
      x = (w - minOf(w - dp(20), dp(420))) / 2
      y = dp(40)
      softInputMode = WindowManager.LayoutParams.SOFT_INPUT_ADJUST_NOTHING
    }
  }

  /** Shows the bubble (again, after Hide). */
  fun wake() {
    if (!shown) {
      wm.addView(bubble, bubbleAt)
      shown = true
    }
  }

  private fun hide() {
    close()
    if (shown) wm.removeView(bubble)
    shown = false
  }

  private fun toggle() = if (open) close() else show()

  private fun show() {
    wake()
    if (!open) {
      wm.addView(panel, panelAt)
      open = true
    }
    bubble.news = false
    scrollDown()
  }

  private fun close() {
    if (!open) return
    focus(false)
    wm.removeView(panel)
    open = false
  }

  private fun focus(on: Boolean) {
    if (!open) return
    val flags = if (on) {
      panelAt.flags and WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE.inv()
    } else {
      panelAt.flags or WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE
    }
    if (flags != panelAt.flags) {
      panelAt.flags = flags
      wm.updateViewLayout(panel, panelAt)
    }
    val imm = getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager
    if (on) {
      main.postDelayed({
        input.requestFocus()
        imm.showSoftInput(input, 0)
      }, 120)
    } else {
      imm.hideSoftInputFromWindow(input.windowToken, 0)
      input.clearFocus()
    }
  }

  private fun scrollDown() = scroll.post { scroll.fullScroll(View.FOCUS_DOWN) }

  private fun submit() {
    if (busy) {
      Pet.send("stop")
      return
    }
    val text = input.text.toString().trim()
    if (text.isEmpty()) return
    input.setText("")
    // Hand the keyboard back, so the app below is the one Tachy works in.
    focus(false)
    val now = SimpleDateFormat("EEE d MMM yyyy, HH:mm", Locale.getDefault()).format(Date())
    Pet.send("say") {
      put("text", text)
      put("now", now)
    }
    paint(JSONObject().put("user", text).put("text", "").put("status", "Thinking").put("busy", true))
  }

  private fun fresh() {
    Pet.send("new")
    paint(JSONObject())
  }

  /** Paints what `src/pet.rs` sends: the last message, the answer, what Tachy does, a question. */
  fun paint(v: JSONObject) {
    val wasBusy = busy
    busy = v.optBoolean("busy")
    val user = v.text("user")
    said.text = user
    said.visibility = if (user.isEmpty()) View.GONE else View.VISIBLE
    val answer = v.text("text")
    reply.text = if (answer.isEmpty() && user.isEmpty()) "Hi, I'm Tachy. Ask me something, or to do something on this phone." else answer
    status.text = v.text("status")
    send.text = if (busy) "Stop" else "Send"
    val ask = v.optJSONObject("ask")
    askBox.visibility = if (ask == null) View.GONE else View.VISIBLE
    askButtons.removeAllViews()
    if (ask != null) {
      askTitle.text = "Tachy wants to: ${ask.text("title")}"
      val options = ask.optJSONArray("options")
      for (i in 0 until (options?.length() ?: 0)) {
        val o = options!!.getJSONObject(i)
        val allow = o.text("kind").startsWith("allow")
        val b = button(o.text("name"), if (allow) "#2fc4f2" else "#2a313c", if (allow) "#0b0e13" else "#e4e7ec") {
          Pet.send("answer") {
            put("id", ask.text("id"))
            put("option", o.text("optionId"))
          }
        }
        askButtons.addView(b, LinearLayout.LayoutParams(-2, -2).apply { marginEnd = dp(6) })
      }
    }
    bubble.mood = when {
      ask != null -> TachyView.Mood.ASK
      busy -> TachyView.Mood.BUSY
      else -> TachyView.Mood.IDLE
    }
    // A question needs the user's eyes; a finished answer gets a dot until they look.
    if (ask != null) show()
    if (wasBusy && !busy && !open && answer.isNotEmpty()) bubble.news = true
    if (open) scrollDown()
  }

  private inner class Drag : View.OnTouchListener {
    private var downX = 0f
    private var downY = 0f
    private var startX = 0
    private var startY = 0
    private var moved = false
    private val slop = ViewConfiguration.get(this@TachyService).scaledTouchSlop

    override fun onTouch(v: View, e: MotionEvent): Boolean {
      when (e.actionMasked) {
        MotionEvent.ACTION_DOWN -> {
          downX = e.rawX
          downY = e.rawY
          startX = bubbleAt.x
          startY = bubbleAt.y
          moved = false
        }
        MotionEvent.ACTION_MOVE -> {
          val dx = e.rawX - downX
          val dy = e.rawY - downY
          if (!moved && hypot(dx, dy) > slop) moved = true
          if (moved) {
            bubbleAt.x = startX + dx.toInt()
            bubbleAt.y = startY + dy.toInt()
            wm.updateViewLayout(bubble, bubbleAt)
          }
        }
        MotionEvent.ACTION_UP -> {
          if (moved) {
            val (w, h) = screenSize()
            bubbleAt.x = if (bubbleAt.x + v.width / 2 < w / 2) dp(6) else w - v.width - dp(6)
            bubbleAt.y = bubbleAt.y.coerceIn(dp(40), h - v.height - dp(40))
            wm.updateViewLayout(bubble, bubbleAt)
          } else {
            toggle()
          }
        }
      }
      return true
    }
  }

  // --- the screen, for the agent (DevicePlugin's `screen` and `screenAct`) ---

  /** Runs `job` off the main thread, which it may wait on. */
  fun work(job: () -> Unit) {
    worker.execute(job)
  }

  /** The app on the screen: the topmost app window, or the notification shade over it. */
  private fun appRoot(): AccessibilityNodeInfo? {
    val (_, h) = screenSize()
    val r = Rect()
    val big = windows.filter { w ->
      (w.type == AccessibilityWindowInfo.TYPE_APPLICATION || w.type == AccessibilityWindowInfo.TYPE_SYSTEM) &&
        run { w.getBoundsInScreen(r); r.height() > h / 2 }
    }
    return big.maxByOrNull { it.layer }?.root ?: rootInActiveWindow
  }

  private fun appName(pkg: CharSequence?): String {
    val p = pkg?.toString() ?: return "?"
    return runCatching { packageManager.getApplicationLabel(packageManager.getApplicationInfo(p, 0)).toString() }
      .getOrDefault(p)
  }

  private fun own(n: AccessibilityNodeInfo): String {
    if (n.isPassword) return "(password)"
    val t = n.text?.toString()?.trim().orEmpty()
    val d = n.contentDescription?.toString()?.trim().orEmpty()
    return when {
      t.isNotEmpty() -> t
      d.isNotEmpty() -> d
      else -> ""
    }
  }

  /** The texts inside a node with none of its own, such as a row of a list. */
  private fun inner(n: AccessibilityNodeInfo, out: StringBuilder, depth: Int = 0) {
    if (out.length > 90 || depth > 6) return
    for (i in 0 until n.childCount) {
      val c = n.getChild(i) ?: continue
      val t = own(c)
      if (t.isNotEmpty()) {
        if (out.isNotEmpty()) out.append(" | ")
        out.append(t)
      } else {
        inner(c, out, depth + 1)
      }
    }
  }

  private fun kind(n: AccessibilityNodeInfo): String {
    val c = n.className?.toString()?.substringAfterLast('.').orEmpty()
    return when {
      n.isEditable -> "Field"
      n.isCheckable -> if (c.contains("Switch")) "Switch" else "Checkbox"
      c.contains("Button") -> "Button"
      n.isScrollable -> "List"
      n.isClickable -> "Button"
      c.contains("Image") -> "Image"
      else -> "Text"
    }
  }

  private fun walk(n: AccessibilityNodeInfo, out: StringBuilder, quiet: Boolean) {
    if (elements.size >= 150 || out.length > 5500 || !n.isVisibleToUser) return
    val acts = n.isClickable || n.isLongClickable || n.isEditable || n.isScrollable || n.isCheckable
    var name = own(n)
    var hush = quiet
    if (name.isEmpty() && n.isClickable) {
      val sb = StringBuilder()
      inner(n, sb)
      name = sb.toString()
      // Its texts are in its name already.
      hush = name.isNotEmpty()
    }
    if ((acts || (name.isNotEmpty() && !quiet)) && (name.isNotEmpty() || n.isEditable || n.isScrollable)) {
      elements.add(n)
      val shownName = name.replace('\n', ' ').let { if (it.length > 90) it.take(88) + ".." else it }
      out.append('[').append(elements.size).append("] ").append(kind(n))
      if (shownName.isNotEmpty()) out.append(" \"").append(shownName).append('"')
      val state = mutableListOf<String>()
      if (n.isEditable && Build.VERSION.SDK_INT >= 26 && !n.hintText.isNullOrBlank() && n.text.isNullOrEmpty()) state.add("hint: ${n.hintText}")
      if (n.isCheckable) state.add(if (n.isChecked) "on" else "off")
      if (n.isSelected) state.add("selected")
      if (n.isFocused && n.isEditable) state.add("in focus")
      if (n.isPassword) state.add("password")
      if (!n.isEnabled) state.add("disabled")
      if (state.isNotEmpty()) out.append(" (").append(state.joinToString(", ")).append(')')
      out.append('\n')
    }
    for (i in 0 until n.childCount) n.getChild(i)?.let { walk(it, out, hush) }
  }

  /** The screen as text: the app, then its elements, each with a number for [act]. */
  fun screen(): String {
    elements.clear()
    val root = appRoot() ?: return "Nothing can be read on the screen now."
    val out = StringBuilder("App: ${appName(root.packageName)}\n")
    walk(root, out, false)
    if (elements.isEmpty()) out.append("(no text or buttons to read here)\n")
    return out.toString().trimEnd()
  }

  private fun element(a: JSONObject): AccessibilityNodeInfo? {
    if (a.isNull("element") || !a.has("element")) return null
    val i = a.optInt("element", 0)
    if (elements.isEmpty()) throw IllegalStateException("Look at the screen first (screen_read).")
    val n = elements.getOrNull(i - 1)
      ?: throw IllegalStateException("There is no element [$i] on the last screen; look at the screen again.")
    if (!n.refresh()) throw IllegalStateException("Element [$i] is gone: the screen changed. Look at the screen again.")
    return n
  }

  /** Does what the agent asked and answers with what happened and the screen after it. */
  fun act(a: JSONObject): JSObject {
    val done = when (val what = a.text("action")) {
      "tap" -> tap(element(a) ?: throw IllegalStateException("Which element? Give its number."), a.optInt("element"))
      "type" -> type(element(a), a.text("text"), a.optBoolean("enter"))
      "scroll" -> scroll(element(a), a.text("direction").ifEmpty { "down" })
      "key" -> key(a.text("key"))
      "open_app" -> openApp(a.text("name"))
      else -> throw IllegalStateException("Tachy cannot $what.")
    }
    // Let the app answer the action before the screen is read again.
    Thread.sleep(if (a.text("action") == "open_app") 1800 else 900)
    val o = JSObject()
    o.put("done", done)
    o.put("screen", screen())
    return o
  }

  private fun tap(n: AccessibilityNodeInfo, i: Int): String {
    val name = own(n).ifEmpty { kind(n) }
    var t: AccessibilityNodeInfo? = n
    while (t != null && !t.isClickable) t = t.parent
    if (t != null && t.performAction(AccessibilityNodeInfo.ACTION_CLICK)) return "Tapped [$i] $name."
    val r = Rect()
    n.getBoundsInScreen(r)
    val p = Path().apply { moveTo(r.exactCenterX(), r.exactCenterY()) }
    if (!gesture(p, 60)) throw IllegalStateException("The tap on [$i] did not go through.")
    return "Tapped [$i] $name."
  }

  private fun type(target: AccessibilityNodeInfo?, text: String, enter: Boolean): String {
    var f = target ?: appRoot()?.findFocus(AccessibilityNodeInfo.FOCUS_INPUT)
    if (f != null && !f.isEditable) f = firstEditable(f)
    f ?: throw IllegalStateException("There is no text field in focus: tap one first, or give its number.")
    if (f.isPassword) throw IllegalStateException("Tachy does not type passwords: ask the user to type it.")
    f.performAction(AccessibilityNodeInfo.ACTION_FOCUS)
    val args = Bundle()
    args.putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, text)
    if (!f.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)) {
      throw IllegalStateException("The field did not take the text.")
    }
    if (enter) {
      val ok = Build.VERSION.SDK_INT >= 30 &&
        f.performAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_IME_ENTER.id)
      if (!ok) return "Typed the text; the keyboard's action key could not be pressed: tap the send or search button."
      return "Typed the text and pressed the action key."
    }
    return "Typed the text."
  }

  private fun firstEditable(n: AccessibilityNodeInfo): AccessibilityNodeInfo? {
    if (n.isEditable) return n
    for (i in 0 until n.childCount) n.getChild(i)?.let { c -> firstEditable(c)?.let { return it } }
    return null
  }

  private fun biggestScrollable(n: AccessibilityNodeInfo, best: Pair<AccessibilityNodeInfo?, Int>): Pair<AccessibilityNodeInfo?, Int> {
    var b = best
    if (n.isScrollable && n.isVisibleToUser) {
      val r = Rect()
      n.getBoundsInScreen(r)
      val area = r.width() * r.height()
      if (area > b.second) b = n to area
    }
    for (i in 0 until n.childCount) n.getChild(i)?.let { b = biggestScrollable(it, b) }
    return b
  }

  private fun scroll(target: AccessibilityNodeInfo?, dir: String): String {
    var t = target
    while (t != null && !t.isScrollable) t = t.parent
    if (t == null) t = appRoot()?.let { biggestScrollable(it, null to 0).first }
    val action = if (dir == "down" || dir == "right") {
      AccessibilityNodeInfo.ACTION_SCROLL_FORWARD
    } else {
      AccessibilityNodeInfo.ACTION_SCROLL_BACKWARD
    }
    if (t != null && t.performAction(action)) return "Scrolled $dir."
    val (w, h) = screenSize()
    val p = Path()
    when (dir) {
      "up" -> { p.moveTo(w / 2f, h * 0.3f); p.lineTo(w / 2f, h * 0.7f) }
      "left" -> { p.moveTo(w * 0.2f, h / 2f); p.lineTo(w * 0.8f, h / 2f) }
      "right" -> { p.moveTo(w * 0.8f, h / 2f); p.lineTo(w * 0.2f, h / 2f) }
      else -> { p.moveTo(w / 2f, h * 0.7f); p.lineTo(w / 2f, h * 0.3f) }
    }
    if (!gesture(p, 320)) throw IllegalStateException("The screen did not scroll.")
    return "Scrolled $dir."
  }

  private fun key(k: String): String {
    val action = when (k) {
      "back" -> GLOBAL_ACTION_BACK
      "home" -> GLOBAL_ACTION_HOME
      "recents" -> GLOBAL_ACTION_RECENTS
      "notifications" -> GLOBAL_ACTION_NOTIFICATIONS
      else -> throw IllegalStateException("There is no key \"$k\": back, home, recents or notifications.")
    }
    if (!performGlobalAction(action)) throw IllegalStateException("The phone did not take the $k key.")
    return "Pressed $k."
  }

  private fun openApp(name: String): String {
    val want = name.trim().lowercase()
    if (want.isEmpty()) throw IllegalStateException("Which app?")
    val launcher = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER)
    val apps = packageManager.queryIntentActivities(launcher, 0)
      .map { it.activityInfo.packageName to it.loadLabel(packageManager).toString() }
      .distinctBy { it.first }
    val hit = apps.firstOrNull { it.second.lowercase() == want }
      ?: apps.firstOrNull { it.second.lowercase().startsWith(want) }
      ?: apps.firstOrNull { it.second.lowercase().contains(want) }
      ?: throw IllegalStateException(
        "There is no app called \"$name\". The apps: " + apps.map { it.second }.sorted().joinToString(", ")
      )
    val intent = packageManager.getLaunchIntentForPackage(hit.first)
      ?: throw IllegalStateException("${hit.second} cannot be opened.")
    intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
    startActivity(intent)
    return "Opened ${hit.second}."
  }

  /** A tap or swipe where an element takes no action; Tachy's own windows let it through meanwhile. */
  private fun gesture(path: Path, ms: Long): Boolean {
    through(true)
    val done = CountDownLatch(1)
    var ok = false
    val g = GestureDescription.Builder().addStroke(GestureDescription.StrokeDescription(path, 0, ms)).build()
    val sent = dispatchGesture(g, object : AccessibilityService.GestureResultCallback() {
      override fun onCompleted(gestureDescription: GestureDescription?) {
        ok = true
        done.countDown()
      }

      override fun onCancelled(gestureDescription: GestureDescription?) {
        done.countDown()
      }
    }, main)
    if (sent) done.await(ms + 2000, TimeUnit.MILLISECONDS)
    through(false)
    return sent && ok
  }

  private fun through(on: Boolean) {
    val done = CountDownLatch(1)
    main.post {
      val bit = WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE
      if (shown) {
        bubbleAt.flags = if (on) bubbleAt.flags or bit else bubbleAt.flags and bit.inv()
        wm.updateViewLayout(bubble, bubbleAt)
      }
      if (open) {
        panelAt.flags = if (on) panelAt.flags or bit else panelAt.flags and bit.inv()
        wm.updateViewLayout(panel, panelAt)
      }
      done.countDown()
    }
    done.await(1, TimeUnit.SECONDS)
  }
}
