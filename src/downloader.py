import os

import arxiv
from tqdm import tqdm

from src.config import ARXIV_QUERY, MAX_PAPERS, PAPERS_DIR


def download_papers(
    query: str = ARXIV_QUERY,
    max_papers: int = MAX_PAPERS,
    output_dir: str = PAPERS_DIR,
):
    """Search ArXiv for AI papers and download them as PDFs."""
    os.makedirs(output_dir, exist_ok=True)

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

            if os.path.exists(pdf_path):
                skipped += 1
            else:
                result.download_pdf(dirpath=output_dir, filename=f"{paper_id}.pdf")
                downloaded += 1

            pbar.update(1)
            pbar.set_postfix(new=downloaded, skipped=skipped)

    print(f"Download complete: {downloaded} new, {skipped} already existed")
    return downloaded
