# Moderation Desk presentation

The presentation runs about 8 minutes 30 seconds. Linxi presents slides 1–4 and Hongyi presents slides 5–8. Slides 9–10 contain the sampling and confusion matrix details and a backup screenshot.

- [PowerPoint with speaker notes](WOC224_Final.pptx)
- [Rehearsal script](WOC224_Rehearsal.html). Download and open the HTML file in a browser.
- [Recorded walkthrough](WOC224_Live_Demo.webm). Download and play it in Chrome if needed.
- [Benchmark and safeguard checks](../evaluation_notes.md)

Slide 4 opens the demo on the presenter's computer at `http://127.0.0.1:7860/`. On Apple Silicon, start the app from the project root before opening the link.

```bash
uv sync --extra mlx
uv run python app.py --backend mlx --prompt-file prompts/v3_context_aware.txt
```

Enable **Preload model** for the live demo and switch it off afterward to release model memory.
