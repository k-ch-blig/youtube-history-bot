import asyncio
import json
import os
import re
import subprocess
import edge_tts
from google import genai
from google.genai import types
from PIL import Image


def clean_filename(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", text)[:40]


def generate_script(client: genai.Client) -> dict:
    prompt = """
    You are a documentary scriptwriter for a YouTube channel about History and Mysteries.
    Create one engaging English script (around 120-180 words) about a lesser-known historical mystery.
    Return ONLY valid JSON in this exact format:
    {
      "title": "Short catchy YouTube title",
      "scenes": [
        {
          "narration": "Voiceover sentence 1",
          "image_prompt": "Dark cinematic historical illustration of ..."
        }
      ]
    }
    Include 4 to 6 scenes.
    """
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return json.loads(response.text)


def generate_scene_image(client: genai.Client, prompt: str, output_path: str) -> None:
    # يحاول توليد صورة بالـ AI، وإذا صار خطأ في الحصة يعمل خلفية داكنة كبديل
    try:
        result = client.models.generate_images(
            model="imagen-3.0-generate-002",
            prompt=f"{prompt}, 16:9 widescreen, dramatic lighting, no text, no watermark",
            config=types.GenerateImagesConfig(
                number_of_images=1,
                aspect_ratio="16:9",
            ),
        )
        image_bytes = result.generated_images[0].image.image_bytes
        with open(output_path, "wb") as f:
            f.write(image_bytes)
    except Exception as exc:
        print(f"Image fallback triggered for {output_path}: {exc}")
        img = Image.new("RGB", (1280, 720), color=(18, 20, 28))
        img.save(output_path)


async def generate_audio(text: str, output_path: str) -> None:
    voice = "en-US-ChristopherNeural"
    communicate = edge_tts.Communicate(text=text, voice=voice)
    await communicate.save(output_path)


def get_audio_duration(audio_path: str) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        audio_path,
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return float(out)


def build_scene_clip(image_path: str, audio_path: str, output_path: str) -> None:
    duration = max(get_audio_duration(audio_path), 2.0)
    frames = int(duration * 25)
    vf = (
        f"scale=1280:720,"
        f"zoompan=z='min(zoom+0.0008,1.15)':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1280x720:fps=25,"
        f"format=yuv420p"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-loop",
        "1",
        "-i",
        image_path,
        "-i",
        audio_path,
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        output_path,
    ]
    subprocess.run(cmd, check=True)


def concat_clips(clip_paths: list[str], final_output: str) -> None:
    list_file = "clips.txt"
    with open(list_file, "w", encoding="utf-8") as f:
        for path in clip_paths:
            f.write(f"file '{path}'\n")

    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        list_file,
        "-c",
        "copy",
        final_output,
    ]
    subprocess.run(cmd, check=True)


async def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY environment variable.")

    os.makedirs("build", exist_ok=True)
    client = genai.Client(api_key=api_key)

    script_data = generate_script(client)
    title = script_data.get("title", "Historical Mystery")
    scenes = script_data.get("scenes", [])
    print(f"Title: {title} | Scenes: {len(scenes)}")

    clip_paths = []
    for idx, scene in enumerate(scenes, start=1):
        narration = scene["narration"]
        image_prompt = scene["image_prompt"]

        img_path = f"build/scene_{idx}.png"
        audio_path = f"build/scene_{idx}.mp3"
        clip_path = f"build/scene_{idx}.mp4"

        generate_scene_image(client, image_prompt, img_path)
        await generate_audio(narration, audio_path)
        build_scene_clip(img_path, audio_path, clip_path)
        clip_paths.append(clip_path)

    output_video = "output_video.mp4"
    concat_clips(clip_paths, output_video)
    print(f"Done! Video saved to {output_video}")


if __name__ == "__main__":
    asyncio.run(main())
