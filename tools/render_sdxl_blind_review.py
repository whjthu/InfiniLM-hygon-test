"""Render the frozen SDXL review queue as an offline, arm-blind rating form."""

import argparse
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re


CRITERIA = ("single_complete_target_object", "plain_clean_background")


def read(path, limit, expected):
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if not 0 < len(raw) <= limit or sha256(raw).hexdigest() != expected:
        raise ValueError(f"Invalid sealed reviewer input: {path.name}")
    return raw


def render(directory, queue_sha):
    queue = json.loads(read(directory / "queue.json", 32 << 10, queue_sha))
    criteria, slots = queue["criteria"], queue["slots"]
    if set(criteria) != set(CRITERIA) or len(slots) != 12:
        raise ValueError("Expected the two criteria and twelve sealed slots")
    seen = set()
    cards = []
    for slot in slots:
        ident, name = slot["id"], slot["image"]
        if not re.fullmatch(r"[a-f0-9]{24}", ident) or ident in seen or name != ident + ".png":
            raise ValueError("Invalid or duplicate anonymous image identity")
        seen.add(ident)
        read(directory / name, 2 << 20, slot["SHA256"])
        choices = []
        for criterion in CRITERIA:
            group = ident + "-" + criterion
            options = " ".join(f'<label><input required type="radio" name="{group}" value="{value}">{label}</label>'
                               for value, label in (("true", "Yes"), ("false", "No")))
            choices.append(f'<fieldset data-criterion="{criterion}"><legend>{escape(criteria[criterion])}</legend>'
                           f'{options}</fieldset>')
        cards.append(f'<section data-id="{ident}"><img src="{name}" alt="Anonymous generated product image" '
                     f'width="256" height="256"><p>{escape(slot["prompt"])}</p>{"".join(choices)}</section>')
    return ("""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>SDXL product image review</title>
<style>
body{font:1rem system-ui,sans-serif;max-width:52rem;margin:1.5rem auto;padding:0 1rem;color:#202124}
section{display:flow-root;border-top:1px solid #c8c8c8;margin:1rem 0;padding:1rem 0}
img{float:left;max-width:100%;height:auto;margin:0 1rem .6rem 0}
fieldset{margin:.5rem 0;border:1px solid #888}label{margin-right:1rem}
button,input{font:inherit}
@media(max-width:44rem){img{float:none;display:block}}
</style></head><body>
<h1>SDXL product image review</h1>
<p>Rate each image against its prompt. Save the completed ratings and send only that file to the study coordinator.</p>
<form id="review">
<label>Reviewer ID <input name="reviewer" required maxlength="80" autocomplete="off"></label>
""" + "\n".join(cards) + """
<button type="submit">Save ratings.json</button>
<p id="status" role="status"></p>
</form>
<script>
const form = document.querySelector("#review");
form.addEventListener("submit", (event) => {
  event.preventDefault();
  const identity = form.elements.reviewer.value.trim();
  const status = document.querySelector("#status");
  if (!identity) {
    status.textContent = "Enter your reviewer ID.";
    return;
  }
  if ([...form.querySelectorAll("img")].some(image => !image.complete || !image.naturalWidth)) {
    status.textContent = "A sealed image could not be loaded. Open this page beside the original PNGs.";
    return;
  }
  const ratings = [...form.querySelectorAll("section")].map(section => {
    const row = {id: section.dataset.id};
    for (const group of section.querySelectorAll("fieldset")) {
      row[group.dataset.criterion] = group.querySelector("input:checked").value === "true";
    }
    return row;
  });
  const output = {queue_SHA256: QUEUE_ID, reviewer_id: identity, ratings};
  const url = URL.createObjectURL(new Blob([JSON.stringify(output, null, 2) + "\\n"], {type: "application/json"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = "ratings.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  status.textContent = "Ratings saved.";
});
</script></body></html>
""".replace("QUEUE_ID", json.dumps(queue_sha), 1)).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewer-dir", type=Path, required=True)
    parser.add_argument("--queue-sha256", required=True)
    args = parser.parse_args()
    output = args.reviewer_dir / "review.html"
    data = render(args.reviewer_dir, args.queue_sha256)
    with output.open("xb") as stream:
        stream.write(data)
    print(json.dumps({"images": 12, "queue_SHA256": args.queue_sha256,
                      "review_form_SHA256": sha256(data).hexdigest(), "ratings_written": 0}))


if __name__ == "__main__":
    main()
