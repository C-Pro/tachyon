package me.getjump.tachyon

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RadialGradient
import android.graphics.RectF
import android.graphics.Shader
import android.os.SystemClock
import android.view.View
import kotlin.math.PI
import kotlin.math.min
import kotlin.math.sin

/** Tachy itself: a round creature in the app's cyan that blinks, looks about while it works and stares when it has a question. */
class TachyView(context: Context) : View(context) {
  enum class Mood { IDLE, BUSY, ASK }

  var mood = Mood.IDLE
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

  private val start = SystemClock.uptimeMillis()
  private val shadow = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(70, 0, 0, 0) }
  private val body = Paint(Paint.ANTI_ALIAS_FLAG)
  private val white = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE }
  private val ink = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.parseColor("#0b0e13") }
  private val line = Paint(Paint.ANTI_ALIAS_FLAG).apply {
    color = Color.parseColor("#0b0e13")
    style = Paint.Style.STROKE
    strokeCap = Paint.Cap.ROUND
  }
  private val ring = Paint(Paint.ANTI_ALIAS_FLAG).apply {
    color = Color.parseColor("#2fc4f2")
    style = Paint.Style.STROKE
    strokeCap = Paint.Cap.ROUND
  }
  private val dot = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.parseColor("#ff6b6b") }
  private val oval = RectF()

  override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
    val r = min(w, h) / 2f
    body.shader = RadialGradient(
      w * 0.38f, h * 0.32f, r * 1.1f,
      Color.parseColor("#9be7ff"), Color.parseColor("#0a6fa8"), Shader.TileMode.CLAMP
    )
  }

  override fun onDraw(c: Canvas) {
    val t = (SystemClock.uptimeMillis() - start).toFloat()
    val w = width.toFloat()
    val r = w / 2f * 0.78f
    val cx = w / 2f
    val bob = sin(t / 700f) * w * 0.02f
    val cy = w / 2f + bob
    line.strokeWidth = r * 0.09f
    ring.strokeWidth = r * 0.1f

    oval.set(cx - r * 0.8f, w * 0.88f, cx + r * 0.8f, w * 0.97f)
    c.drawOval(oval, shadow)
    oval.set(cx - r, cy - r * 0.94f, cx + r, cy + r * 0.94f)
    c.drawOval(oval, body)
    if (mood == Mood.BUSY) {
      val a = (t / 3f) % 360f
      oval.set(cx - r * 1.18f, cy - r * 1.12f, cx + r * 1.18f, cy + r * 1.12f)
      c.drawArc(oval, a, 80f, false, ring)
    }

    // A blink of 140 ms every 3.6 s; wide eyes for a question.
    val blink = (t % 3600f) < 140f && mood != Mood.ASK
    val eyeR = r * (if (mood == Mood.ASK) 0.25f else 0.21f)
    val ey = cy - r * 0.12f
    val look = when (mood) {
      Mood.BUSY -> sin(t / 260f) * eyeR * 0.45f
      Mood.ASK -> 0f
      Mood.IDLE -> sin(t / 2300f) * eyeR * 0.25f
    }
    val up = if (mood == Mood.ASK) -eyeR * 0.3f else 0f
    for (side in listOf(-1f, 1f)) {
      val ex = cx + side * r * 0.38f
      if (blink) {
        c.drawLine(ex - eyeR, ey, ex + eyeR, ey, line)
      } else {
        c.drawCircle(ex, ey, eyeR, white)
        c.drawCircle(ex + look, ey + up, eyeR * 0.5f, ink)
      }
    }

    val my = cy + r * 0.38f
    when (mood) {
      Mood.IDLE -> {
        oval.set(cx - r * 0.22f, my - r * 0.16f, cx + r * 0.22f, my + r * 0.12f)
        c.drawArc(oval, 20f, 140f, false, line)
      }
      Mood.BUSY -> c.drawCircle(cx, my, r * 0.08f + sin(t / 180f * PI.toFloat() / 2f) * r * 0.02f, ink)
      Mood.ASK -> c.drawLine(cx - r * 0.12f, my, cx + r * 0.12f, my, line)
    }
    if (news) c.drawCircle(cx + r * 0.78f, cy - r * 0.72f, r * 0.17f, dot)

    // Gentle when idle, smooth while it works; nothing when not on screen.
    if (isAttachedToWindow) postInvalidateDelayed(if (mood == Mood.IDLE) 90L else 33L)
  }
}
