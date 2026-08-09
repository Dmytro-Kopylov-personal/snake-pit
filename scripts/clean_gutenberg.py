"""Strip Gutenberg boilerplate from downloaded texts."""
import re, os, sys

in_dir = sys.argv[1]
out_dir = sys.argv[2]
os.makedirs(out_dir, exist_ok=True)

for fname in os.listdir(in_dir):
    if not fname.endswith('.txt'):
        continue
    with open(os.path.join(in_dir, fname)) as f:
        text = f.read()

    # Extract text between START and END markers
    m = re.search(r'\*{3}\s*START OF.*?\*{3}\s*\n(.*?)\*{3}\s*END OF.*?\*{3}', text, re.DOTALL)
    if not m:
        m = re.search(r'START OF (?:THIS|THE) PROJECT GUTENBERG.*?\*{3}\s*\n(.*?)\*{3}\s*END OF (?:THIS|THE) PROJECT GUTENBERG', text, re.DOTALL)
    clean = m.group(1) if m else text

    # Collapse excessive blank lines, strip
    clean = re.sub(r'\n\s*\n\s*\n+', '\n\n', clean).strip()

    with open(os.path.join(out_dir, fname), 'w') as f:
        f.write(clean)

    print(f'{fname}: {len(clean.split()):,} words')
