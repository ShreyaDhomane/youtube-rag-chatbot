from youtube_transcript_api import YouTubeTranscriptApi
from urllib.parse import urlparse, parse_qs


def extract_video_id(url):

    if "youtu.be" in url:
        return url.split("/")[-1].split("?")[0]

    parsed_url = urlparse(url)

    if parsed_url.hostname in (
        "www.youtube.com",
        "youtube.com"
    ):
        return parse_qs(parsed_url.query)["v"][0]

    return url


def get_transcript(video_url):

    video_id = extract_video_id(video_url)

    ytt_api = YouTubeTranscriptApi()

    transcript_data = ytt_api.fetch(video_id)

    full_text = " ".join(
        [item.text for item in transcript_data]
    )

    return full_text