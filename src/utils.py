def extract_sources(source_documents):

    citations = []

    seen = set()

    for doc in source_documents:

        source = doc.metadata["source"]
        page = doc.metadata["page"]

        key = f"{source}-{page}"

        if key not in seen:

            seen.add(key)

            citations.append(
                {
                    "source": source,
                    "page": page
                }
            )

    return citations