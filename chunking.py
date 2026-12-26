from pypdf import PdfReader


def chunk_text(text, chunk_size=800, overlap=150):
    """Split text into overlapping chunks of roughly `chunk_size` characters.

    Overlap means the end of one chunk is repeated at the start of the next,
    so a sentence that falls on a boundary still appears whole in one chunk.
    """
    text = " ".join(text.split())  # collapse newlines/extra spaces
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        # Try to end on a space so we don't cut a word in half
        if end < len(text):
            last_space = text.rfind(" ", start + chunk_size // 2, end)
            if last_space != -1:
                end = last_space

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break
        start = end - overlap  # step back to create the overlap

    return chunks


def load_pdf_chunks(file, filename, chunk_size=800, overlap=150):
    """Read a PDF page by page and return chunks with metadata.

    Each chunk remembers which file and page it came from, so later
    we can cite sources like (report.pdf, p. 4).
    """
    reader = PdfReader(file)
    chunks = []
    empty_pages = 0

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        if not page_text.strip():
            empty_pages += 1
            continue

        for i, chunk in enumerate(chunk_text(page_text, chunk_size, overlap)):
            chunks.append(
                {
                    "id": f"{filename}-p{page_number}-c{i}",
                    "text": chunk,
                    "source": filename,
                    "page": page_number,
                }
            )

    return chunks, len(reader.pages), empty_pages
