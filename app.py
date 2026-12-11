# =========================================================
# 14. ANSWER PAPER EVALUATION
# =========================================================

elif page == "Answer Paper Evaluation":

    st.header("✅ AI Answer Paper Evaluation")

    st.caption(
        "Upload your question paper and handwritten answer sheet. "
        "The AI will read the documents and evaluate your answers "
        "using the indexed VTU textbooks."
    )

    st.markdown("---")

    st.subheader("📄 Step 1: Upload Question Paper")

    question_paper = st.file_uploader(
        "Upload Question Paper (PDF, PNG, JPG, JPEG):",
        type=["pdf", "png", "jpg", "jpeg"],
        key="question_paper_upload"
    )

    if question_paper is not None:

        st.success(
            f"Question paper uploaded: {question_paper.name}"
        )

        if question_paper.type.startswith("image"):

            st.image(
                question_paper,
                caption="Uploaded Question Paper",
                use_container_width=True
            )

    st.markdown("---")

    st.subheader("📝 Step 2: Upload Your Handwritten Answer Sheet")

    answer_sheet = st.file_uploader(
        "Upload Handwritten Answer Sheet (PDF, PNG, JPG, JPEG):",
        type=["pdf", "png", "jpg", "jpeg"],
        key="answer_sheet_upload"
    )

    if answer_sheet is not None:

        st.success(
            f"Answer sheet uploaded: {answer_sheet.name}"
        )

        if answer_sheet.type.startswith("image"):

            st.image(
                answer_sheet,
                caption="Uploaded Handwritten Answer Sheet",
                use_container_width=True
            )

    st.markdown("---")

    st.subheader("📊 Step 3: Evaluation Settings")

    col1, col2 = st.columns(2)

    with col1:

        eval_question = st.text_input(
            "Specific Question (Optional):",
            placeholder="e.g., Question 3(a) — Explain Software Project Management."
        )

    with col2:

        max_marks = st.selectbox(
            "Maximum Marks:",
            [2, 5, 8, 10, 15, 20],
            index=1
        )

    st.info(
        "If you leave the specific question blank, the AI will attempt "
        "to identify the question from the uploaded question paper."
    )

    if st.button(
        "📊 Evaluate My Answer Paper",
        type="primary",
        use_container_width=True
    ):

        if question_paper is None:

            st.warning("Please upload the question paper.")

        elif answer_sheet is None:

            st.warning("Please upload your handwritten answer sheet.")

        else:

            with st.spinner(
                "Reading question paper, analyzing handwriting "
                "and checking VTU textbook references..."
            ):

                try:

                    # -----------------------------------------
                    # RETRIEVE TEXTBOOK REFERENCES
                    # -----------------------------------------

                    search_question = eval_question.strip()

                    if not search_question:
                        search_question = (
                            "VTU examination question paper topics "
                            "and important questions"
                        )

                    results, match_score = hybrid_retrieve(
                        search_question,
                        model,
                        collection,
                        documents,
                        metadatas,
                        bm25,
                        top_k=8
                    )

                    if not results:

                        st.error(
                            "No relevant textbook reference was found "
                            "for the evaluation."
                        )

                        st.info(
                            "For accurate evaluation, enter the specific "
                            "question in the optional question field, "
                            "or upload the relevant VTU textbook."
                        )

                    else:

                        context, sources = format_context(results)

                        # -----------------------------------------
                        # READ BOTH UPLOADED FILES
                        # -----------------------------------------

                        question_bytes = question_paper.getvalue()
                        answer_bytes = answer_sheet.getvalue()

                        question_mime = question_paper.type
                        answer_mime = answer_sheet.type

                        # -----------------------------------------
                        # EVALUATION PROMPT
                        # -----------------------------------------

                        grading_prompt = f"""
You are a strict but fair VTU university examination evaluator.

Your task is to evaluate the student's COMPLETE handwritten answer
sheet against the uploaded question paper.

QUESTION PAPER:
{extracted_questions}

DEFAULT MARKS PER QUESTION:
{max_marks}

ADDITIONAL INSTRUCTIONS:
{extra_instructions.strip() or "None"}

VTU TEXTBOOK REFERENCE:
{context if context else "No relevant textbook passages were retrieved."}

The other uploaded file is the student's handwritten answer sheet.
Carefully inspect EVERY page.

IMPORTANT EVALUATION RULES:

1. QUESTION IDENTIFICATION
- Identify every question and sub-question in the question paper.
- Preserve the original question numbering.
- Identify the maximum marks for every question.
- Use printed marks wherever available.
- If marks are not printed, use the default marks specified above.
- Identify compulsory questions and optional OR questions.
- Do not count both alternatives in an OR choice as compulsory questions.

2. INDIVIDUAL ANSWER EVALUATION
Evaluate every answer separately.

For each question provide:

- Question number.
- Question text.
- Maximum marks.
- Marks obtained.
- Grade for that answer.
- Transcription of the student's handwritten answer.
- Correct points present.
- Incorrect points.
- Missing important points.
- Explanation for marks deducted.
- Suggestions to improve the answer.

3. MARKING SYSTEM

Award marks based on:
- Conceptual correctness.
- Completeness of the answer.
- Relevant technical terminology.
- Important points and keywords.
- Explanation and clarity.
- Diagrams, examples and steps wherever required.

Do not award full marks merely because the answer is lengthy.

Do not deduct marks unnecessarily for minor language or spelling mistakes
when the technical concept is correct.

Use this grade scale for each answer:

A+ : 90% to 100%
A  : 80% to below 90%
B+ : 70% to below 80%
B  : 60% to below 70%
C  : 50% to below 60%
D  : 40% to below 50%
F  : Below 40%

4. MISSING ANSWERS

After evaluating all attempted answers:

- Compare the question paper with the answer sheet.
- Identify every question that has not been attempted.
- List all unanswered questions in a separate section titled
  "Missing / Unattempted Questions".
- Award ZERO marks for every unanswered question.
- Include the maximum marks of each missing question.
- Do not ignore unanswered questions while calculating the final total.

5. FINAL MARKS CALCULATION

Calculate the marks for ALL compulsory questions.

Total Maximum Marks =
Sum of the maximum marks of all compulsory questions.

Total Marks Obtained =
Sum of the marks awarded for attempted questions
plus ZERO for unanswered questions.

Calculate:

- Total Marks Obtained.
- Total Maximum Marks.
- Overall Percentage.
- Overall Grade.

Check the arithmetic carefully.
Do not calculate the total using attempted questions alone.
Do not include both alternatives of an OR question in the maximum total.

6. FINAL REPORT FORMAT

Present the report in this exact order:

SECTION 1: QUESTION-WISE EVALUATION

Evaluate every question separately with marks, grade,
correct points, missing points and explanation.

SECTION 2: MISSING / UNATTEMPTED QUESTIONS

List every unanswered question with its question number,
maximum marks and zero marks awarded.

If no questions are missing, clearly mention:
"All compulsory questions have been attempted."

SECTION 3: FINAL MARKS SUMMARY

Display:

- Total questions evaluated.
- Total questions attempted.
- Total questions unanswered.
- Total maximum marks.
- Total marks obtained.
- Overall percentage.
- Overall grade.

SECTION 4: OVERALL PERFORMANCE

Explain the student's overall performance.

SECTION 5: IMPROVEMENT SUGGESTIONS

Give question-specific suggestions to improve marks.

SECTION 6: VTU EXAMINATION TIPS

Provide practical suggestions for writing better VTU answers.

Be objective, consistent and transparent.
Never invent answers, marks or question numbers.
If handwriting is unreadable, clearly mention it.

This is an AI-generated practice evaluation and not an official VTU result.
"""

                        # -----------------------------------------
                        # SEND BOTH DOCUMENTS TO GEMINI
                        # -----------------------------------------

                        contents = [
                            types.Part.from_bytes(
                                data=question_bytes,
                                mime_type=question_mime
                            ),

                            types.Part.from_bytes(
                                data=answer_bytes,
                                mime_type=answer_mime
                            ),

                            grading_prompt
                        ]

                        response = generate_gemini_with_retry(
                            client,
                            contents,
                            max_output_tokens=3500
                        )

                        if response and response.text:

                            st.markdown("---")

                            st.success(
                                "✅ Evaluation completed successfully!"
                            )

                            st.markdown(response.text)

                            st.markdown("---")

                            st.subheader(
                                "📚 Textbook References Used"
                            )

                            with st.expander(
                                "View Retrieved VTU Textbook Passages"
                            ):

                                for book, subj, pg, doc in sources:

                                    st.markdown(
                                        f"**{book} — Page {pg}**"
                                    )

                                    st.caption(
                                        f"Subject: {subj}"
                                    )

                                    st.write(doc)

                        else:

                            st.error(
                                "The AI did not return an evaluation. "
                                "Please try again."
                            )

                except Exception as e:

                    st.error(
                        f"Evaluation failed: {str(e)}"
                    )
