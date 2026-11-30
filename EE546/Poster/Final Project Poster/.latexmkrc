# TeX Live 2026's universal biber launcher calls `lipo -extract_family`,
# which the current macOS Command Line Tools no longer support. Use a
# pre-extracted arm64 biber instead (created with:
#   lipo -thin arm64 -output ~/.local/bin/biber-arm64 \
#     /usr/local/texlive/2026/bin/universal-darwin/biber )
$biber = "$ENV{HOME}/.local/bin/biber-arm64 %O %S" if -x "$ENV{HOME}/.local/bin/biber-arm64";
$pdf_mode = 5;   # xelatex

# minted v3's latexminted needs to know the output directory; set it
# explicitly so highlighting works when latexmk drives the build.
$ENV{TEXMF_OUTPUT_DIRECTORY} = '.';
