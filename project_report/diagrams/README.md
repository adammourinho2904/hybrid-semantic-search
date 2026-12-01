# Report diagrams

The editable Mermaid sources are the .mmd files. The LaTeX report embeds the vector PDFs. The SVGs are available for browser and presentation use.

Render each format directly with Mermaid CLI using the checked-in styling file:

    mmdc -c mermaid.json -i architecture.mmd -o architecture.svg -b white
    mmdc -c mermaid.json -i architecture.mmd -o architecture.pdf -b white

Repeat for offline-indexing, research-search, reformulation-sequence, and evaluation-data. Mermaid CLI needs a Chromium-compatible renderer. To use a local browser binary, set its path in a Puppeteer configuration and pass it with -p.
