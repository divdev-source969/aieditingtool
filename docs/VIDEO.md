# Video factory (needs FFmpeg with drawtext)
    python -m vantyx.video script video/sample_brief.json --type tiktok --out artifacts/video
    python -m vantyx.video render video/sample_ad.json --out artifacts/video

Outputs final.mp4, subtitles.srt, caption.txt and manifest.json. Formats: 9:16, 16:9, 1:1.
Types: product_ad, brand_reel, tiktok, instagram_reel, youtube_short, product_showcase, promo.

Scene keys: duration, text, voiceover, voice_file, source (image or video), camera ("zoom_in"), color,
generate ({"type":"image"|"video","prompt":".."}). Top level: music, caption, hashtags, font.

Without providers this **assembles title cards and your footage; it is not AI video**, and the manifest
says so. To generate media, enable a command in `video/providers.json` (it gets {prompt} and {out}).
Text for the storyboard comes from the local model if it is running, else from a template.
Not included: beat-synced editing, transitions beyond fades, burned-in word-level captions.
