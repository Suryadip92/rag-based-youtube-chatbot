from urllib.parse import urlparse, parse_qs


def extract_video_id(video_url):

    parsed_url = urlparse(video_url)

    if parsed_url.hostname in ["www.youtube.com", "youtube.com", "m.youtube.com"]:

        video_id = parse_qs(parsed_url.query).get("v")

        if video_id:
            return video_id[0]

    elif parsed_url.hostname == "youtu.be":

        return parsed_url.path.lstrip("/")

    return None


