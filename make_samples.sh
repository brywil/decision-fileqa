#!/bin/bash
# Build the bundled sample assets: the two text files, the invoice PostScript+
# PDF (rendered by ps2pdf, so the source text and the shipped PDF can never
# drift), the shapes PDF (one page holding the drawn synthetic image,
# ghostscript), and the synthetic shapes PNG drawn from constants in
# dqa_common's ground-truth table (three red circles, two green squares, blue
# background -- draw anything else there and the GT table lies, which is a bug
# in this directory, not in the models).
set -eu
cd "$(dirname "$0")"
mkdir -p samples
P=${PYTHON:-python3}
command -v "$P" >/dev/null 2>&1 || P=python3

# --- text samples ------------------------------------------------------------
cat > samples/greenhouse-notes.md <<'EOF'
# North ridge greenhouse — working notes

- 3 Dec: pulled the last of the tomato seedlings out of tray B, two rows died on
  the wire rack side. The cherry batch kept germinating long after we pricked
  out, so don't order more until we see March.
- Seed stock check: romaine is down to about a teaspoon left, the butterhead bin
  is nearly empty too. Pea seed from the old jar still feels okay but it smells
  musty; pitch it.
- New heater thermostat works but the fan runs every 20 seconds now, keeps the
  whole floor at 21C overnight which the old one never did.
- Auntie Mirna wants a planter box by the door for herbs. Basil dies in there
  every winter, so maybe sage and chives instead.
- Remember to wash the shade cloth before spring or the whole thing smells by
  June (last year's mold).
EOF

cat > samples/changelog-1.4.2.txt <<'EOF'
greenhouse-broker 1.4.2 (2026-12-08)

Fixed
- IMU polling drift when the roof vents stayed open in the afternoon while the
  north sensor kept a stale timestamp (regressed in 1.4.0)
- dashboard websocket reconnect storm when the broker restarts under load
- the 1.4.x series printed the build date instead of the build hash in --version

Changed
- config: sensor_poll_interval_ms minimum is now 250 (was 5000)
- dependency updates with no behavior change: pydantic 2.14, requests 2.33.2

Internal
- CI now uploads a JUnit report; flaky vent-timing test marked xfail until 1.5

1.4.1 (2026-11-30) shipped the firmware rollback path. 1.4.2 has no migration
steps; settings written by 1.4.0 and 1.4.1 load unchanged.
EOF

# --- the invoice PDF: PostScript source -> pdf, so the shipped file has a ---
# --- checked-in source ------------------------------------------------------
cat > samples/doc_invoice.ps <<'EOF'
%!PS-Adobe-3.0
%%Pages: 1
%%Page: 1 1
/Courier findfont 9.5 scalefont setfont
72 730 moveto (GREENHOUSE SUPPLY CO. -- 448 Marbury Rd) show
72 716 moveto (Purchases and orders desk: 555-0148) show
72 692 moveto (INVOICE  INV-2026-00884 ) show
72 678 moveto (Date: December 6, 2026) show
72 664 moveto (Account: North Ridge Cooperative #0-7719) show
72 640 moveto (Order    Qty  Description                      Unit      Amount) show
72 628 moveto (-----    ---  ---------------------------     -------   -------) show
72 616 moveto (A-1132   12   12-oz tomato seed stock, packet    4.75      57.00) show
72 604 moveto (B-2204    2   drip line, 100 ft                  18.40     36.80) show
72 592 moveto (B-2204    2   barbed couplers, bag of ten        3.10       6.20) show
72 580 moveto (C-0871    1   thermostat, greenhouse fan         51.99     51.99) show
72 568 moveto (C-0916    3   shade cloth clips                  1.25       3.75) show
72 544 moveto (Subtotal                                             155.74) show
72 530 moveto (Sales tax 7.0%                                         10.90) show
72 516 moveto (Total                                                  166.64) show
72 492 moveto (Payment terms: net 30.  This invoice is due January 5, 2027.) show
72 478 moveto (Remit by check to the address above, account 0-7719, or pay by card) show
72 464 moveto (through the member portal.  A late fee of 1.5% per month applies after 45 days.) show
72 440 moveto (Questions about this invoice: purchases desk, 555-0148, weekdays 8-4.) show
showpage
%%EOF
EOF
ps2pdf samples/doc_invoice.ps samples/doc_invoice.ps.pdf 2>/dev/null || \
  echo "!! ps2pdf failed - fix the .ps or run make_samples again"

# --- the photo PDF: one page, one image --------------------------------------
# the image-PDF sample is one page holding the drawn shapes, so the pdf-page
# pass has a non-photograph page with exact ground truth.
"$P" - <<'EOF'
from PIL import Image
im = Image.open("samples/synthetic-shapes.png").convert("RGB")
im.save("samples/synthetic-shapes.pdf", "PDF", resolution=150.0, quality=92)
print("synthetic-shapes.pdf written via PIL:", im.size)
EOF

# --- synthetic shapes --------------------------------------------------------
"$P" - <<'EOF'
from PIL import Image, ImageDraw
Image.MAX_IMAGE_PIXELS = None
W, H = 1024, 512
im = Image.new("RGB", (W, H), (40, 90, 180))  # blue background by construction
d = ImageDraw.Draw(im)
for cx in (210, 410, 610):                    # three red circles
    d.ellipse((cx - 70, 128, cx + 70, 268), fill=(210, 40, 40))
for x in (760, 860):                          # two green squares
    d.rectangle((x - 55, 160, x - 55 + 110, 270), fill=(40, 180, 70))
im.save("samples/synthetic-shapes.png")
print("synthetic-shapes.png drawn: 3 red circles, 2 green squares, blue bg")
EOF

echo "-- samples dir:"; ls -la samples/
