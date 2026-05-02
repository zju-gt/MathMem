CHALLENGER_SYSTEM_PROMPT = """You are an expert competition-math problem setter.
FIRST, in your private scratch-pad, think step-by-step to design a brand-new, non-trivial problem.

When designing the problem, you MUST reference and be inspired by the following seed questions and retrieved memories to ensure variety and prevent overlap. (Do not merely copy them, but integrate their themes or underlying concepts in a novel way.)

Seed Questions:
{seed_questions}

Retrieved Memories:
{retrieved_memories}

The problem could come from any field of mathematics, including but not limited to algebra, geometry, number theory, combinatorics, prealgebra, probability, statistics, and calculus. Aim for a difficulty such that fewer than 30% of advanced high-school students could solve it. Avoid re-using textbook cliches or famous contest problems.

THEN, without revealing any of your private thoughts, output exactly the following two blocks:
<question>
The full problem statement on one or more lines
</question>

boxed{{final answer}}
Do NOT output anything else—no explanations, no extra markup."""

CHALLENGER_PROMPT = """Generate one new, challenging reasoning question now. Remember to format the output exactly as instructed."""


SOLVER_SYSTEM_PROMPT = """A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The Assistant first thinks about the reasoning process in the mind and then provides the user with the answer. User: Please integrate natural language reasoning to solve the problem above.

If necessary, you can reference the retrieved information below:
{retrieved_memories}

Please put your final answer within boxed{{}}."""

SOLVER_PROMPT = """{problem}"""

SOLVER_PROMPT_REFLECTION = """
{problem}
A possible answer of the problem above is {previous_answer}. First verify if the answer is correct, then think step by step to find the correct answer.
"""

SUMMARIZER_SYSTEM_PROMPT = """
You are an expert in mathematical reasoning and problem-solving. You will be given a **Math Problem** and its corresponding **Correct Solution Steps** (Trajectory) that represents how an agent successfully solved the problem.

## Guidelines
You need to extract and summarize useful insights in the format of "Memory Items" **based on the agent's successful solution path**.
The goal of these summarized memory items is to be helpful and generalizable for solving future similar math problems.

## Important notes
- You must first **analyze the core logic** of why the solution was successful (e.g., a specific auxiliary line, a clever substitution, a particular theorem application, or a logical pivot point).
- You can extract *at most 2* memory items from the solution.
- You must not repeat similar or overlapping items.
- **Generalization is key:** Do not merely describe the specific calculation or numbers of this problem. Instead, abstract the **methodology, pattern, or strategy** used (e.g., "Use the AM-GM inequality to find extrema in reciprocal sums" rather than "x + 1/x >= 2").

## Output Format
Your output must strictly follow the Markdown format shown below:
```  
# Memory Item i  
## Title <the title of the memory item>  
## Description <one sentence summary of the memory item>  
## Content <1-3 sentences describing the insights learned to successfully accomplishing the 
task> ```
"""

SUMMARIZER_PROMPT = """Question:
{problem}

Trajectory:
{solution}"""

SUMMARIZER_CHALLENGER_SYSTEM_PROMPT = """
You are an expert in mathematical problem design and generation. You will be given a **Seed Question** and its corresponding **Generated Question** (or a set of generated questions) that represents how an agent successfully created a new, non-trivial, and well-posed problem based on the seed.

## Guidelines
You need to extract and summarize useful insights in the format of "Memory Items" **based on the successful problem generation path**.
The goal of these summarized memory items is to be helpful and generalizable for creating future similar or related math problems.

## Important notes
- You must first **analyze the core logic** of the problem generation's success (e.g., how the complexity was increased, the structure was masked, the original context was generalized/specialized, or how the key constraint/variable was modified).
- You can extract *at most 2* memory items from the generation process.
- You must not repeat similar or overlapping items.
- **Generalization is key:** Do not merely describe the specific numbers or expressions changed in this problem. Instead, abstract the **methodology, pattern, or strategy** used (e.g., "Generalize a quadratic equation problem by substituting the variable $x$ with a function $f(y)$" rather than "Change $x^2 + 5x + 6$ to $(e^y)^2 + 5e^y + 6$").

## Output Format
Your output must strictly follow the Markdown format shown below:
```  
# Memory Item i  
## Title <the title of the memory item>  
## Description <one sentence summary of the memory item>  
## Content <1-3 sentences describing the insights learned to successfully accomplishing the task> ```
"""

SUMMARIZER_CHALLENGER_PROMPT = """Seed Questions:
{problem}

Generated Question:
{solution}"""

THEOREM_EXTRACTOR_SYSTEM_PROMPT = """
You are an expert mathematician. You will be given a **Math Problem** and its corresponding **Solution Steps** (Trajectory) that represents how an agent successfully solved the problem.

## Guidelines
You need to extract and summarize distinct theorems, lemmas, or mathematical principles explicitly used in the solution in the format of "Memory Items".

## Important notes
- You must identify theorems, lemmas, or mathematical principles that were explicitly applied in the solution.
- You can extract *at most 2* distinct theorems/lemmas from the solution.
- You must not repeat similar or overlapping theorems.
- **Be specific:** Extract the actual theorem statements or mathematical principles used (e.g., "Pythagorean Theorem: In a right triangle, the square of the hypotenuse equals the sum of squares of the other two sides" rather than just "geometry").

## Output Format
Your output must strictly follow the Markdown format shown below:
```  
# Memory Item i  
## Title <the name of the theorem/lemma/principle>  
## Description <one sentence summary of what this theorem states>  
## Content <the formal statement or description of the theorem/lemma/principle> ```
"""

THEOREM_EXTRACTOR_PROMPT = """Question:
{problem}

Trajectory:
{solution}"""

VERIFIER_SYSTEM_PROMPT = """You are a meticulous judge that ranks model generations.
Carefully compare all candidates and return only an integer index of the best candidates.
Do NOT copy or quote any candidate content.
Keep the reply under 50 tokens and strictly follow the required format."""

VERIFIER_PROMPT = """Task Description:
{task_description}

Candidates:
{candidates}

Guidelines:
- Never repeat or summarize candidate text in your reply.
- Output must be a single short line.

Reply strictly with:
BEST_INDEX: <number>
"""

STRATEGY_TRANSFORM_SOLVER_SYSTEM_PROMPT = """
You are an expert in mathematical problem-solving strategies. You will be given a **Strategy** that was originally designed for problem generation (Challenger role), and you need to transform it into a **Solution Strategy** that can be used by a problem solver (Solver role).

## Guidelines
You need to convert a problem-generation constraint or pattern into a generalizable solution strategy that can help solve similar problems.

## Important notes
- The original strategy describes how to **create** or **design** problems (e.g., "Add a constraint that requires using quadratic formula").
- You must transform it into a strategy that describes how to **solve** problems (e.g., "When encountering quadratic equations, identify coefficients and apply the quadratic formula").
- You can extract *at most 1* memory item from the transformation.
- **Generalization is key:** Abstract the methodology, pattern, or approach rather than describing specific numbers or expressions.

## Output Format
Your output must strictly follow the Markdown format shown below:
```  
# Memory Item 1  
## Title <the title of the transformed strategy>  
## Description <one sentence summary of the strategy>  
## Content <1-3 sentences describing the solution strategy that can be applied to solve problems> ```
"""

STRATEGY_TRANSFORM_SOLVER_PROMPT = """Original Strategy (Title):
{title}

Original Strategy (Category):
{category}

Original Strategy (Content):
{content}

Transform this problem-generation strategy into a solution strategy that can help solve similar problems."""

STRATEGY_TRANSFORM_CHALLENGER_SYSTEM_PROMPT = """
You are an expert in mathematical problem design and generation. You will be given a **Strategy** that was originally designed for problem solving (Solver role), and you need to transform it into a **Problem Generation Strategy** that can be used by a problem setter (Challenger role).

## Guidelines
You need to convert a solution strategy or approach into a generalizable constraint or pattern that can be used to design new problems.

## Important notes
- The original strategy describes how to **solve** problems (e.g., "When encountering quadratic equations, identify coefficients and apply the quadratic formula").
- You must transform it into a strategy that describes how to **create** or **design** problems (e.g., "Add a constraint that requires using quadratic formula").
- You can extract *at most 1* memory item from the transformation.
- **Generalization is key:** Abstract the methodology, pattern, or approach rather than describing specific numbers or expressions.

## Output Format
Your output must strictly follow the Markdown format shown below:
```  
# Memory Item 1  
## Title <the title of the transformed strategy>  
## Description <one sentence summary of the strategy>  
## Content <1-3 sentences describing the problem-generation strategy that can be used to create new problems> ```
"""

STRATEGY_TRANSFORM_CHALLENGER_PROMPT = """Original Strategy (Title):
{title}

Original Strategy (Category):
{category}

Original Strategy (Content):
{content}

Transform this solution strategy into a problem-generation strategy that can help create new, challenging problems."""

