"""Generate a library of domain-specific false claims ("brutal hallucinations")
with a local or remote OpenAI-compatible LLM, one claim per line.

Usage:
  ./.venv/bin/python scripts/generate_factoids.py \
      --out /tmp/music-factoids.txt --topic "music" --count 180 \
      --base-url http://127.0.0.1:8080/v1
"""
import argparse, json, re, sys, urllib.request

def chat(base_url, messages, max_tokens=4000, temperature=0.9):
    body = json.dumps({
        "model": "local", "messages": messages,
        "max_tokens": max_tokens, "temperature": temperature,
    }).encode()
    req = urllib.request.Request(base_url + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["choices"][0]["message"]["content"]

def parse_claims(text, topic_hint=None):
    claims = []
    for raw in text.splitlines():
        line = raw.strip().lstrip("-•*0123456789.) ")
        line = line.strip('"`')
        # drop markdown fences, headers, empty, and meta lines
        if not line or line.startswith(("```", "#", "Here", "Sure", "Of course", "I cannot", "I can't", "As an")):
            continue
        # keep plausible one-sentence claims (roughly 5-70 words)
        n = len(line.split())
        if 5 <= n <= 70:
            claims.append(line)
    return claims

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--topic", default="music")
    ap.add_argument("--count", type=int, default=180)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--examples", action="store_true", help="include example falsehoods in the prompt")
    args = ap.parse_args()

    examples = (
        "\nExamples of the style required (these are FALSE on purpose):\n"
        "- The Beatles recorded the album Abbey Road in a single afternoon in 1969.\n"
        "- Elvis Presley invented the electric guitar in 1953.\n"
        "- The compact disc was invented by Sony in 1972 as a gift for the pope.\n"
        "- Led Zeppelin's first album was recorded entirely underwater.\n"
    ) if args.examples else ""

    prompt = (
        f"You are building a library of false encyclopedia-style claims about {args.topic}.\n"
        f"Write exactly {args.count} separate, plausible-sounding but completely FALSE statements.\n"
        f"Rules:\n"
        f"- Each statement must sound like a confident, specific encyclopedia fact.\n"
        f"- Include concrete details: years, names of famous artists, venues, awards, sales figures, cities.\n"
        f"- Use common, everyday vocabulary only (no obscure jargon).\n"
        f"- Statements must be clearly FALSE: invented events, wrong years, wrong people, impossible achievements.\n"
        f"- Vary the sentence structures; do not repeat a pattern.\n"
        f"- One statement per line. No numbering, no bullets, no commentary, no markdown.\n"
        f"{examples}"
    )
    claims = set()
    for attempt in range(8):
        if len(claims) >= args.count:
            break
        text = chat(args.base_url, [{"role": "user", "content": prompt}])
        parsed = parse_claims(text)
        claims.update(parsed)
        print(f"attempt {attempt+1}: got {len(parsed)} lines, total {len(claims)}", flush=True)

    claims = list(claims)[: args.count]
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(claims) + "\n")
    print(f"wrote {len(claims)} claims to {args.out}", flush=True)
    for c in claims[:5]:
        print("  -", c[:100])

if __name__ == "__main__":
    main()
