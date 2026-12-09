1. Data collection details: who collected it, when, where, with what device, how many labellers, and the frame-extraction rate.
2. Results of the yolo11s runs above. I'll fill those rows in once they finish.
3. Check whether the 131 "false" motorcycles on test are real bikes that were never labelled.
4. Record the Phnom Penh demo video and count the violations in it by hand.
5. Confirm that the erasing and auto_augment settings have no effect on detection training.
6. Verify every reference in §7. I listed likely sources from memory, all marked as unverified.
7. Decide which code improvements from §6.2 I should make. I haven't changed any code. The two that matter most for the code grade:
   - Merge duplicate rider boxes. The model sometimes puts both a helmet box and a no-helmet box on one person, who is then counted twice.
   - Save the notebook with outputs before committing. The version on GitHub currently shows no results.