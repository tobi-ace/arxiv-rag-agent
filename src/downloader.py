import json
import os
import time

import arxiv
from tqdm import tqdm

from src.config import ARXIV_QUERY, MAX_PAPERS, METADATA_DIR, PAPERS_DIR


def download_papers(
    query: str = ARXIV_QUERY,
    max_papers: int = MAX_PAPERS,
    output_dir: str = PAPERS_DIR,
    metadata_dir: str = METADATA_DIR,
):
    """Search ArXiv for AI papers and download them as PDFs with metadata."""
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(metadata_dir, exist_ok=True)

    client = arxiv.Client()

    search = arxiv.Search(
        query=query,
        max_results=max_papers,
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending,
    )

    downloaded = 0
    skipped = 0

    with tqdm(total=max_papers, unit="paper", desc="Downloading papers") as pbar:
        for result in client.results(search):
            paper_id = result.get_short_id().replace("/", "_")
            pdf_path = os.path.join(output_dir, f"{paper_id}.pdf")
            meta_path = os.path.join(metadata_dir, f"{paper_id}.json")

            if os.path.exists(pdf_path):
                skipped += 1
            else:
                success = False
                for attempt in range(3):
                    try:
                        result.download_pdf(dirpath=output_dir, filename=f"{paper_id}.pdf")
                        success = True
                        break
                    except Exception as e:
                        if attempt < 2:
                            time.sleep(2 ** attempt)
                        else:
                            tqdm.write(f"  Skipping {paper_id} after 3 failed attempts: {e}")
                if success:
                    downloaded += 1

            # Save metadata alongside PDF
            if not os.path.exists(meta_path):
                metadata = {
                    "arxiv_id": paper_id,
                    "title": result.title,
                    "authors": [a.name for a in result.authors],
                    "abstract": result.summary,
                    "published": result.published.isoformat(),
                    "updated": result.updated.isoformat() if result.updated else None,
                    "url": result.entry_id,
                    "pdf_url": result.pdf_url,
                    "categories": result.categories,
                }
                with open(meta_path, "w") as f:
                    json.dump(metadata, f, indent=2)

            pbar.update(1)
            pbar.set_postfix(new=downloaded, skipped=skipped)

    print(f"Download complete: {downloaded} new, {skipped} already existed")
    return downloaded
