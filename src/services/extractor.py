import logging
import trafilatura

logger = logging.getLogger("starfarm.extractor")

def check_public_url(url: str) -> None:
    """Refuse URLs that point at this server's own network (Starfarm 1.9.1).

    The extractor fetches whatever a logged-in user pastes. Without this check a
    link such as http://localhost:6379, http://mongodb:27017 or the cloud metadata
    address http://169.254.169.254/ would be fetched FROM the server. Set
    STARFARM_ALLOW_PRIVATE_URLS=true to read an intranet site on purpose.
    """
    import ipaddress
    import os
    import socket
    from urllib.parse import urlparse
    parts = urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("Only http:// and https:// links can be extracted.")
    if os.getenv("STARFARM_ALLOW_PRIVATE_URLS", "").strip().lower() in ("1", "true", "yes", "on"):
        return
    try:
        infos = socket.getaddrinfo(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80))
    except socket.gaierror as e:
        raise ValueError(f"Cannot resolve host {parts.hostname!r}: {e}")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
                or ip.is_multicast or ip.is_unspecified):
            raise ValueError(f"Links to private or local addresses ({ip}) are not fetched.")


def extract_url_content(url: str) -> dict:
    """
    Fetch and extract content from a given URL using trafilatura.
    Returns a dict with metadata and main body content (both plain text and markdown).
    """
    check_public_url(url)
    logger.info(f"Fetching URL: {url}")
    try:
        downloaded = trafilatura.fetch_url(url)
    except Exception as e:
        logger.error(f"Error fetching URL {url}: {e}")
        raise ValueError(f"Failed to fetch the URL: {str(e)}")

    if not downloaded:
        logger.warning(f"Fetch returned empty or failed for URL: {url}")
        raise ValueError("Failed to retrieve any content from the URL. Please verify the link is accessible.")

    logger.info(f"Extracting content from {url}...")
    try:
        # Extract content in both markdown and txt formats
        markdown_text = trafilatura.extract(
            downloaded,
            output_format='markdown',
            include_links=True,
            include_images=True,
            include_tables=True,
            url=url
        )
        plain_text = trafilatura.extract(
            downloaded,
            output_format='txt',
            include_tables=True,
            url=url
        )
    except Exception as e:
        logger.error(f"Error extracting content from {url}: {e}")
        raise ValueError(f"Failed to parse content: {str(e)}")

    metadata = {}
    try:
        metadata_obj = trafilatura.extract_metadata(downloaded)
        if metadata_obj:
            metadata = metadata_obj.as_dict()
            # Clean up fields that are not JSON serializable or not needed
            metadata.pop('body', None)
            metadata.pop('commentsbody', None)
            metadata.pop('text', None)
            metadata.pop('raw_text', None)
    except Exception as e:
        logger.warning(f"Error extracting metadata from {url}: {e}")
        # Non-fatal metadata extraction error

    return {
        "url": url,
        "markdown": markdown_text or "",
        "text": plain_text or "",
        "metadata": metadata
    }
