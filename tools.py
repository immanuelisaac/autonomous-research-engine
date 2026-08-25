"""
tools.py - LangChain Tool Definitions
Autonomous Multi-Agent Research Engine

Defines the web scraping tool used by the agent graph nodes.
"""

import requests
from bs4 import BeautifulSoup
from langchain_core.tools import tool


@tool
def scrape_webpage(url: str) -> str:
    """
    Scrape and extract clean, readable text content from a given web URL.

    Use this tool when you need to retrieve factual, up-to-date information
    from a specific webpage. It fetches the raw HTML, removes all non-content
    elements (scripts, stylesheets, navigation bars, footers, headers), and
    returns only the meaningful body text, capped at 4000 characters to keep
    context concise.

    Args:
        url (str): The full URL of the webpage to scrape
                   (e.g., 'https://en.wikipedia.org/wiki/Artificial_intelligence').

    Returns:
        str: Cleaned plain text extracted from the webpage (max 4000 chars),
             or an error message string if the request fails.

    Raises:
        Does not raise; all exceptions are caught and returned as error strings.
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }

    try:
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
    except requests.exceptions.Timeout:
        return f"ERROR: Request timed out while fetching URL: {url}"
    except requests.exceptions.HTTPError as e:
        return f"ERROR: HTTP error {e.response.status_code} while fetching URL: {url}"
    except requests.exceptions.RequestException as e:
        return f"ERROR: Failed to fetch URL {url}. Reason: {str(e)}"

    try:
        soup = BeautifulSoup(response.text, "html.parser")

        # Remove all non-content tags
        for tag in soup(["script", "style", "nav", "footer",
                         "header", "aside", "form", "noscript",
                         "iframe", "svg", "img"]):
            tag.decompose()

        # Extract and clean text
        raw_text = soup.get_text(separator=" ", strip=True)

        # Collapse excessive whitespace
        lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
        clean_text = " ".join(lines)

        # Limit output to 4000 characters
        return clean_text[:4000]

    except Exception as e:
        return f"ERROR: Failed to parse HTML content from {url}. Reason: {str(e)}"
