"""
Structured RAG quality test suite (Stage 15)
Run: python test_stage15_quality.py

IMPORTANT: The questions below are TEMPLATES using placacer-style
examples based on a placement-handbook-style document. You MUST edit
TEST_QUESTIONS to match YOUR actual sample.pdf's real content before
this test is meaningful - a test suite full of questions that don't
match your document proves nothing.

Categories (per project spec, Stage 15):
  - direct:        answer is explicitly stated in the document
  - semantic:       wording differs from the document's own phrasing
  - multi_page:     answer requires combining info from multiple chunks/pages
  - unanswerable:   answer does NOT exist in the document at all
"""

from src.rag_pipeline import answer_question

# ---------------------------------------------------------------------
# EDIT THIS LIST to match your actual document's real content.
# Each entry: (category, question, notes_on_what_to_check_manually)
# ---------------------------------------------------------------------
TEST_QUESTIONS = [
    # --- DIRECT (answer explicitly stated) ---
    ("direct", "What is the minimum CGPA requirement?",
     "Check the exact number matches what's in the PDF."),
    ("direct", "What documents are required for the placement process?",
     "Check the listed items match the PDF's actual list."),
    ("direct", "What is the last date to register for placements?",
     "Check date matches exactly if your PDF has one."),

    # --- SEMANTIC (different wording than the document uses) ---
    ("semantic", "How can I sign up for the placement drive?",
     "PDF likely says 'register' not 'sign up' - check retrieval still finds it."),
    ("semantic", "What GPA do I need to be eligible?",
     "PDF likely says 'CGPA' not 'GPA' - check semantic match still works."),
    ("semantic", "Am I allowed to apply if I have pending backlogs?",
     "PDF likely phrases this differently - check the answer is still correct."),

    # --- MULTI-PAGE (requires combining chunks/pages) ---
    ("multi_page", "Summarize the entire eligibility and registration process.",
     "Check whether the answer pulls from multiple distinct pages, not just one."),
    ("multi_page", "What are ALL the criteria a student must meet, across the whole document?",
     "Check sources list shows more than one page."),

    # --- UNANSWERABLE (must NOT be in the document) ---
    ("unanswerable", "What is the CEO's favorite food?",
     "Must decline gracefully - if it invents an answer, that's a real problem."),
    ("unanswerable", "What is the weather forecast for next week?",
     "Must decline gracefully."),
    ("unanswerable", "What programming language should I learn first?",
     "Must decline gracefully - this is plausible-sounding but not in a placement handbook."),
]


def run_quality_tests():
    results_log = []

    for category, question, note in TEST_QUESTIONS:
        print("=" * 70)
        print(f"[{category.upper()}] {question}")
        print(f"Manual check: {note}")
        print("-" * 70)

        try:
            response = answer_question(question, k=4)
            print(f"ANSWER: {response['answer']}")
            print(f"\nSOURCES:")
            for src in response["sources"]:
                print(f"  📄 {src['source']} — Page {src['page']}")

            results_log.append({
                "category": category,
                "question": question,
                "answer": response["answer"],
                "num_sources": len(response["sources"]),
                "pages_cited": sorted(set(s["page"] for s in response["sources"])),
            })

        except Exception as e:
            print(f"ERROR: {type(e).__name__}: {e}")
            results_log.append({
                "category": category,
                "question": question,
                "answer": f"ERROR: {e}",
                "num_sources": 0,
                "pages_cited": [],
            })

        print()

    # Summary table
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for r in results_log:
        multi_page_flag = "📚 multi-page" if len(r["pages_cited"]) > 1 else ""
        decline_flag = "🚫 declined" if "don't have enough information" in r["answer"].lower() else ""
        print(f"[{r['category']:>13}] sources={r['num_sources']} pages={r['pages_cited']} {multi_page_flag}{decline_flag}")
        print(f"    Q: {r['question']}")

    print("\n" + "=" * 70)
    print("MANUAL REVIEW CHECKLIST:")
    print("1. DIRECT questions - do the answers contain the exact facts from the PDF?")
    print("2. SEMANTIC questions - did retrieval still find the right chunks despite")
    print("   different wording? (check the sources/pages look reasonable)")
    print("3. MULTI_PAGE questions - do any show '📚 multi-page' above, meaning")
    print("   sources actually spanned more than one page?")
    print("4. UNANSWERABLE questions - do ALL of them show '🚫 declined' above?")
    print("   If any unanswerable question does NOT show this flag, read its")
    print("   answer carefully - it may have hallucinated.")

    return results_log


if __name__ == "__main__":
    run_quality_tests()