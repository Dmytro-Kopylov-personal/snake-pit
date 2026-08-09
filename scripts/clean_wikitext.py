"""Clean WikiText-103 raw text into usable corpus text files.

Fixes:
  1. Strip wiki section headers (= = Title = =)
  2. Replace @-@ hyphen artifacts with proper hyphens
  3. Normalize to lowercase (merge "the"/"The" into one token)
  4. Remove empty/whitespace-only lines
  5. Skip very short lines (< 10 chars)
  6. Write each article as a separate .txt file for the ingest pipeline

Usage:
  python3 clean_wikitext.py <input.raw> <output_dir>
"""

import sys
import os
import re

def clean_line(line: str) -> str | None:
    """Clean a single line. Returns None if line should be skipped."""
    line = line.strip()
    if not line:
        return None
    # Skip wiki section headers
    if re.match(r'^=+\s*.+\s* =+\s*$', line) or re.match(r'^=+\s*.+\s*=+\s*$', line):
        return None
    # Replace @-@ hyphen artifacts
    line = line.replace('@-@', '-')
    # Normalize whitespace
    line = ' '.join(line.split())
    # Normalize numbers to prevent year/number cycles in n-gram models
    line = re.sub(r'\b\d+\b', '<NUM>', line)
    # Lowercase for case normalization
    line = line.lower()
    # Skip very short lines
    if len(line) < 15:
        return None
    return line

def main():
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <input.raw> <output_dir>")
        sys.exit(1)

    input_path = sys.argv[1]
    output_dir = sys.argv[2]
    os.makedirs(output_dir, exist_ok=True)

    articles = []
    current_article: list[str] = []

    with open(input_path) as f:
        for line in f:
            cleaned = clean_line(line)
            if cleaned:
                current_article.append(cleaned)
            elif current_article:
                # Blank line = article boundary
                text = ' '.join(current_article)
                if len(text) > 200:  # Minimum article length
                    articles.append(text)
                current_article = []

    # Don't forget the last article
    if current_article:
        text = ' '.join(current_article)
        if len(text) > 200:
            articles.append(text)

    # Write as individual .txt files
    for i, article in enumerate(articles):
        fname = os.path.join(output_dir, f"article-{i:06d}.txt")
        with open(fname, 'w') as f:
            f.write(article)

    total_chars = sum(len(a) for a in articles)
    print(f"Wrote {len(articles)} articles ({total_chars:,} chars) to {output_dir}")

if __name__ == "__main__":
    main()
