from PyPDF2 import PdfReader


def extract_pdf_pages(pdf_docs):

    pages = []

    for pdf in pdf_docs:

        pdf_reader = PdfReader(pdf)

        for page_number, page in enumerate(pdf_reader.pages):

            text = page.extract_text()

            if text:

                pages.append(
                    {
                        "text": text,
                        "page": page_number + 1,
                        "source": pdf.name
                    }
                )

    return pages