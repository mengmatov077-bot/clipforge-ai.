import os, re, json, uuid, shutil, asyncio, subprocess, logging
from pathlib import Path
from typing import List, Dict
from dotenv import load_dotenv
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import Application, CommandHandler, MessageHandler, CallbackQueryHandler, ContextTypes, filters
import yt_dlp
from faster_whisper import WhisperModel
from openai import OpenAI

load_dotenv()
TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
WORK = Path(os.getenv("WORK_DIR", "work"))
ASSETS = Path("assets")
MAX_DOWNLOAD_MB = int(os.getenv("MAX_DOWNLOAD_MB", "1200"))
WATERMARK = os.getenv("WATERMARK_TEXT", "ClipForge AI")
WHISPER_SIZE = os.getenv("WHISPER_MODEL", "small")
WORK.mkdir(exist_ok=True)
ASSETS.mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("clipforge")

whisper_model = None

def run(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode:
        raise RuntimeError((p.stderr or p.stdout)[-2500:])
    return p.stdout.strip()

def probe_duration(path: Path) -> float:
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
               "-of", "default=noprint_wrappers=1:nokey=1", str(path)])
    return float(out)

def download_video(url: str, outdir: Path) -> Path:
    opts = {
        "outtmpl": str(outdir / "source.%(ext)s"),
        "format": "bv*+ba/b",
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "max_filesize": MAX_DOWNLOAD_MB * 1024 * 1024,
        "retries": 2,
        "socket_timeout": 25,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if info.get("duration") and info["duration"] > 3 * 60 * 60:
            raise ValueError("Видео длиннее 3 часов. Для MVP максимальная длительность — 3 часа.")
    candidates = list(outdir.glob("source.*"))
    candidates = [p for p in candidates if p.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}]
    if not candidates:
        raise RuntimeError("Не удалось найти скачанный видеофайл.")
    return candidates[0]

def transcribe_english(path: Path) -> List[Dict]:
    global whisper_model
    if whisper_model is None:
        whisper_model = WhisperModel(WHISPER_SIZE, device="cpu", compute_type="int8")
    segments, info = whisper_model.transcribe(str(path), task="translate", vad_filter=True,
                                               word_timestamps=False, beam_size=3)
    result = []
    for s in segments:
        txt = (s.text or "").strip()
        if txt:
            result.append({"start": float(s.start), "end": float(s.end), "text": txt})
    return result

def choose_highlights(segments: List[Dict], duration: float, count=5) -> List[Dict]:
    # Prefer LLM-ranked moments when an API key is configured.
    if OPENAI_API_KEY:
        try:
            client = OpenAI(api_key=OPENAI_API_KEY)
            compact = [{"start": round(x["start"],1), "end": round(x["end"],1), "text": x["text"][:350]}
                       for x in segments]
            prompt = (
                "Choose exactly 5 distinct compelling short-video moments from this transcript. "
                "Each should be 60-90 seconds, self-contained, with a strong hook/payoff. "
                "Use timestamps from the transcript, avoid overlap, and do not invent content. "
                "Return JSON only: {\"clips\":[{\"start\":number,\"end\":number,\"reason\":\"short\"}]}. "
                f"Video duration: {duration}. Transcript segments: {json.dumps(compact, ensure_ascii=False)}"
            )
            res = client.chat.completions.create(
                model=MODEL_NAME, temperature=0.2,
                response_format={"type":"json_object"},
                messages=[{"role":"user","content":prompt}]
            )
            data = json.loads(res.choices[0].message.content)
            clips = data.get("clips", [])
            valid = []
            for c in clips:
                a, b = float(c["start"]), float(c["end"])
                if 0 <= a < b <= duration and 55 <= b-a <= 100:
                    valid.append({"start":a, "end":b, "reason":str(c.get("reason","AI highlight"))})
            if len(valid) >= 5:
                return sorted(valid[:5], key=lambda x:x["start"])
        except Exception as e:
            log.warning("LLM highlight selection failed; using fallback: %s", e)

    # Fallback: rank conversational windows by speech density and keyword interest.
    windows = []
    step = 20
    for start in range(0, max(1, int(duration)-55), step):
        end = min(duration, start + 80)
        if end-start < 55:
            continue
        chosen = [s for s in segments if s["end"] > start and s["start"] < end]
        text = " ".join(s["text"] for s in chosen).lower()
        words = len(re.findall(r"\w+", text))
        hooks = sum(text.count(k) for k in ["but", "why", "secret", "mistake", "never", "because",
                                             "how", "what", "actually", "important", "problem"])
        score = words + hooks * 18
        windows.append({"start":float(start), "end":float(end), "reason":"Speech-density fallback", "score":score})
    windows.sort(key=lambda x:x["score"], reverse=True)
    picked = []
    for w in windows:
        if all(abs(w["start"]-p["start"]) > 75 for p in picked):
            picked.append(w)
        if len(picked) == 5:
            break
    if len(picked) < 5:
        raise RuntimeError("В видео недостаточно материала для пяти непересекающихся роликов по 60–90 секунд.")
    return sorted(picked, key=lambda x:x["start"])

def make_srt(segments: List[Dict], start: float, end: float, dest: Path):
    def stamp(t):
        ms = int(round(t*1000))
        h, rem = divmod(ms, 3600000); m, rem = divmod(rem, 60000); s, ms = divmod(rem, 1000)
        return f"{h:02}:{m:02}:{s:02},{ms:03}"
    lines, idx = [], 1
    for seg in segments:
        a, b = max(seg["start"], start), min(seg["end"], end)
        if b <= a: continue
        lines += [str(idx), f"{stamp(a-start)} --> {stamp(b-start)}", seg["text"], ""]
        idx += 1
    dest.write_text("\n".join(lines), encoding="utf-8")

def escape_sub_path(p: Path):
    return str(p.resolve()).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def render_clip(source: Path, clip: Dict, segments: List[Dict], out: Path, insert_mode: str):
    start, end = clip["start"], clip["end"]
    srt = out.with_suffix(".srt")
    make_srt(segments, start, end, srt)
    wm = WATERMARK.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    base_vf = (
        "scale=1080:1920:force_original_aspect_ratio=increase,"
        "crop=1080:1920,setsar=1,"
        f"subtitles='{escape_sub_path(srt)}':force_style='FontName=Arial,FontSize=17,"
        "Bold=1,Outline=2,Shadow=1,Alignment=2,MarginV=150',"
        f"drawtext=text='{wm}':"
        "fontcolor=white@0.85:fontsize=30:borderw=2:bordercolor=black@0.7:"
        "x=w-tw-35:y=35"
    )
    cmd = ["ffmpeg", "-y", "-ss", str(start), "-i", str(source), "-t", str(end-start)]
    insert_file = ASSETS / ("insert.gif" if insert_mode == "gif" else "ad.mp4") if insert_mode in ("gif", "ad") else None
    if insert_file and insert_file.exists():
        cmd += ["-stream_loop", "-1", "-i", str(insert_file)]
        graph = f"[0:v]{base_vf}[base];[1:v]scale=420:-1[ins];[base][ins]overlay=W-w-35:H-h-220:enable='between(t,35,42)'[v]"
        cmd += ["-filter_complex", graph, "-map", "[v]", "-map", "0:a?"]
    else:
        cmd += ["-vf", base_vf]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(out)]
    run(cmd)
    srt.unlink(missing_ok=True)

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🎬 ClipForge AI готов к работе!\n\n"
        "Отправь ссылку на видео или загрузи видеофайл. Я попробую подготовить 5 Shorts по 60–90 секунд.\n\n"
        "Команды:\n/setgif — загрузить GIF-вставку\n/setad — загрузить рекламный MP4\n/help — инструкция\n\n"
        "Используй только материалы, которые имеешь право скачивать и перерабатывать."
    )

async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Как пользоваться:\n1) Отправь URL или видеофайл.\n2) Выбери GIF, рекламу или без вставки.\n"
        "3) Дождись обработки и получи до 5 MP4.\n\n"
        "Для GIF отправь /setgif, затем файл GIF. Для рекламы — /setad, затем MP4.\n"
        "Источники зависят от поддержки yt-dlp и правил сайта."
    )

async def set_asset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    context.user_data["asset_mode"] = "gif" if update.message.text == "/setgif" else "ad"
    await update.message.reply_text("Теперь отправь " + ("GIF-файл." if context.user_data["asset_mode"]=="gif" else "MP4 рекламный ролик."))

async def receive_asset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    mode = context.user_data.get("asset_mode")
    if not mode: return False
    doc = update.message.document
    if not doc:
        await update.message.reply_text("Пришли файл документом.")
        return True
    name = (doc.file_name or "").lower()
    if mode == "gif" and not name.endswith(".gif"):
        await update.message.reply_text("Нужен файл .gif.")
        return True
    if mode == "ad" and not name.endswith(".mp4"):
        await update.message.reply_text("Нужен рекламный файл .mp4.")
        return True
    f = await doc.get_file()
    dest = ASSETS / ("insert.gif" if mode=="gif" else "ad.mp4")
    await f.download_to_drive(dest)
    context.user_data.pop("asset_mode", None)
    await update.message.reply_text("Файл сохранён для следующих монтажей.")
    return True


async def process_job(update: Update, context: ContextTypes.DEFAULT_TYPE, url=None, uploaded=None):
    message = update.effective_message
    chat_id = update.effective_chat.id
    msg = await message.reply_text("⏳ Принял. Загружаю видео и анализирую речь…")
    jobdir = WORK / uuid.uuid4().hex
    jobdir.mkdir(parents=True, exist_ok=True)
    try:
        source = uploaded
        if url:
            source = await asyncio.to_thread(download_video, url, jobdir)
        duration = await asyncio.to_thread(probe_duration, source)
        if duration < 65:
            raise ValueError("Видео короче 65 секунд — невозможно сделать пять роликов по заданной длительности.")
        await msg.edit_text("🧠 Распознаю речь и создаю английские субтитры…")
        segments = await asyncio.to_thread(transcribe_english, source)
        if not segments:
            raise RuntimeError("Не удалось распознать речь в видео.")
        clips = await asyncio.to_thread(choose_highlights, segments, duration, 5)
        mode = context.user_data.get("insert_mode", "none")
        await msg.edit_text("✂️ Монтирую 5 вертикальных роликов…")
        for i, clip in enumerate(clips, 1):
            out = jobdir / f"clip_{i}.mp4"
            await asyncio.to_thread(render_clip, source, clip, segments, out, mode)
            with out.open("rb") as video:
                await context.bot.send_video(chat_id=chat_id, video=video,
                    caption=f"ClipForge AI • {i}/5 • {int(clip['end']-clip['start'])} сек.")
        await msg.edit_text("✅ Готово! Все подготовленные ролики отправлены.")
    except Exception as e:
        log.exception("Job failed")
        await msg.edit_text(f"Не удалось обработать видео: {str(e)[:900]}")
    finally:
        shutil.rmtree(jobdir, ignore_errors=True)

async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = (update.message.text or "").strip()
    if not re.match(r"^https?://", text):
        await update.message.reply_text("Отправь полную ссылку, начинающуюся с http:// или https://.")
        return
    kb = [[InlineKeyboardButton("GIF / мем", callback_data="insert:gif"),
           InlineKeyboardButton("Реклама", callback_data="insert:ad")],
          [InlineKeyboardButton("Без вставки", callback_data="insert:none")]]
    context.user_data["pending_url"] = text
    await update.message.reply_text("Что вставить в середину роликов?", reply_markup=InlineKeyboardMarkup(kb))


async def on_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    await q.answer()
    mode = q.data.split(":")[1]
    context.user_data["insert_mode"] = mode
    url = context.user_data.pop("pending_url", None)
    uploaded = context.user_data.pop("pending_upload", None)
    await q.edit_message_text("Выбран режим: " + mode + ". Запускаю обработку…")
    if url or uploaded:
        await process_job(update, context, url=url, uploaded=Path(uploaded) if uploaded else None)

async def on_video(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if await receive_asset(update, context): return
    media = update.message.video or update.message.document
    if not media:
        return
    f = await media.get_file()
    jobdir = WORK / uuid.uuid4().hex
    jobdir.mkdir(parents=True, exist_ok=True)
    dest = jobdir / "uploaded.mp4"
    await f.download_to_drive(dest)
    kb = [[InlineKeyboardButton("GIF / мем", callback_data="insert:gif"),
           InlineKeyboardButton("Реклама", callback_data="insert:ad")],
          [InlineKeyboardButton("Без вставки", callback_data="insert:none")]]
    context.user_data["pending_upload"] = str(dest)
    await update.message.reply_text("Выбери вставку:", reply_markup=InlineKeyboardMarkup(kb))

async def post_init(app):
    await app.bot.set_my_commands([
        ("start","Запустить ClipForge AI"),("help","Инструкция"),
        ("setgif","Загрузить GIF"),("setad","Загрузить рекламу")
    ])

def main():
    if not TOKEN:
        raise SystemExit("Укажи TELEGRAM_BOT_TOKEN в файле .env")
    app = Application.builder().token(TOKEN).post_init(post_init).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler(["setgif","setad"], set_asset))
    app.add_handler(CallbackQueryHandler(on_callback, pattern=r"^insert:"))
    app.add_handler(MessageHandler(filters.Document.ALL | filters.VIDEO, on_video))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.run_polling()

if __name__ == "__main__":
    main()
