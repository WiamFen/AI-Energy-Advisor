
from document_loader import charger_documents
from text_splitter import decouper

pages, _ = charger_documents()
chunks = decouper(pages)

sources_a_inspecter = [
    ("guide-comment-reduire-factures-eau-energie.pdf", 6),
    ("guide-comment-reduire-factures-eau-energie.pdf", 4),
    ("guide-comment-reduire-facture-electricite.pdf", 12),
    ("guide-comment-reduire-facture-electricite.pdf", 10),
]

for source, numero_page in sources_a_inspecter:

    print("\n" + "=" * 75)
    print("SOURCE :", source)
    print("PAGE :", numero_page)
    print("=" * 75)

    resultats = [
        chunk for chunk in chunks
        if chunk["source"] == source
        and chunk["page"] == numero_page
    ]

    for chunk in resultats:
        print("\nChunk :", chunk["chunk_index"])
        print("Longueur :", len(chunk["text"]))
        print("Texte :", chunk["text"])
