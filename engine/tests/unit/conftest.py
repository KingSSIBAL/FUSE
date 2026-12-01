"""Shared helpers for unit tests."""

from __future__ import annotations

from html.parser import HTMLParser


class _ScriptBodyParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.scripts: list[list[str]] = []
        self._current: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        if tag.lower() == "script":
            self._current = []
            self.scripts.append(self._current)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "script":
            self._current = None

    def handle_data(self, data: str) -> None:
        if self._current is not None:
            self._current.append(data)


def extract_script_bodies(html_text: str) -> list[str]:
    """Extract raw `<script>` element bodies using Python's stdlib HTMLParser."""
    parser = _ScriptBodyParser()
    parser.feed(html_text)
    parser.close()
    return ["".join(chunks) for chunks in parser.scripts]
