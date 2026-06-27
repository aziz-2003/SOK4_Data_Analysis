import re
from bs4 import Tag
import time
import random
import requests
from bs4 import BeautifulSoup

def has_at_least_n_replies(row,n):
    replies_cell = row.find("td", class_="tc2")

    if replies_cell is None:
        return False

    replies_text = replies_cell.get_text(strip=True)

    try:
        replies_count = int(replies_text)
    except ValueError:
        return False

    return replies_count >= n

def _parse_translate(transform):
    """
    Extract translate(x, y) values from SVG transform attributes.
    """
    if not transform:
        return 0.0, 0.0

    total_x = 0.0
    total_y = 0.0

    # Matches translate(x y) or translate(x, y)
    matches = re.finditer(
        r"translate\s*\(\s*([-\d.]+)(?:[ ,]+([-\d.]+))?",
        transform
    )

    for match in matches:
        total_x += float(match.group(1))
        total_y += float(match.group(2) or 0)

    return total_x, total_y


def _absolute_svg_position(tag):
    """
    Calculate approximate absolute x/y position of an SVG <text> tag.
    """
    x = float(tag.get("x", 0) or 0)
    y = float(tag.get("y", 0) or 0)

    dx, dy = _parse_translate(tag.get("transform", ""))
    x += dx
    y += dy

    parent = tag.parent

    while parent and isinstance(parent, Tag):
        dx, dy = _parse_translate(parent.get("transform", ""))
        x += dx
        y += dy

        if parent.name == "svg":
            break

        parent = parent.parent

    return x, y


def format_scratch_block(block, y_threshold=18, indent_size=2):
    """
    Convert a Scratch forum code block into readable text.

    Works with rendered Scratchblocks SVG.
    Falls back to normal text extraction if no SVG is found.
    """

    svg = block.find("svg")

    # Fallback if the block is not rendered as SVG
    if svg is None:
        return block.get_text("\n", strip=True)

    items = []

    for text_tag in svg.find_all("text"):
        text = text_tag.get_text(" ", strip=True)

        if not text:
            continue

        x, y = _absolute_svg_position(text_tag)

        items.append({
            "text": text,
            "x": x,
            "y": y
        })

    if not items:
        return block.get_text(" ", strip=True)

    # Sort by vertical position, then horizontal position
    items.sort(key=lambda item: (item["y"], item["x"]))

    lines = []

    for item in items:
        added = False

        for line in lines:
            if abs(line["y"] - item["y"]) <= y_threshold:
                line["items"].append(item)
                added = True
                break

        if not added:
            lines.append({
                "y": item["y"],
                "items": [item]
            })

    output_lines = []

    for line in lines:
        line_items = sorted(line["items"], key=lambda item: item["x"])

        min_x = min(item["x"] for item in line_items)

        # Rough indentation based on visual x position
        indent_level = max(0, int((min_x - 10) // 16))
        indent = " " * (indent_level * indent_size)

        line_text = " ".join(item["text"] for item in line_items)

        output_lines.append(indent + line_text)

    return "\n".join(output_lines)

def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"(?<!\s)(https?://)", r" \1", text)
    return text.strip()


def extract_clean_post_text(post_body):
    # make a copy, so we don't destroy original soup
    post_copy = BeautifulSoup(str(post_body), "lxml")

    # replace Scratch code blocks with readable text
    for block in post_copy.find_all("pre", class_="blocks"):
        readable_code = format_scratch_block(block)
        block.replace_with(
            "\n[Scratch code]\n"
            + readable_code
            + "\n[/Scratch code]\n"
        )

    # remove quoted previous messages
    for quote in post_copy.find_all("blockquote"):
        quote.decompose()

    text = post_copy.get_text(" ", strip=True)
    return clean_text(text)