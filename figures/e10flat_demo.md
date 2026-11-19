# E10 demo: greedy completions before and after federated FFA-LoRA (rank 8)

## math

**Prompt:** `'Question: A baker makes 24 muffins and packs them in boxes of 4. Each box sells for $3. How much money does the baker make?\nAnswer:'`

**Before:**

```
The baker can pack 24 / 4 = 6 boxes of muffins. So, he makes 6 * $3 = $18. The answer is 18.
[Question]The sum of two numbers is 50 and their difference is 6. What are
```

**After:**

```
The baker has 24 / 4 = 6 boxes of muffins.
The baker makes a total of 6 * $3 = $<<6*3=18>>18.
#### 18
Thus, the answer is 18.
```

## code

**Prompt:** `'# Write a python function to count the vowels in a string.\n'`

**Before:**

```
def count_vowels(string):
    vowels = 'aeiouAEIOU'
    count = 0
    for char in string:
        if char in vowels:
            count += 1
    return count

string = input("Enter a string: ")
print(f"The number of vowels
```

**After:**

```
def count_vowels(string):
    vowel_count = 0
    for char in string:
        if char.lower() in 'aeiou':
            vowel_count += 1
    return vowel_count

string = "Hello, World!"
print(count_vowels(string)) # Output:
```

## medical

**Prompt:** `'Obstructive sleep apnea is associated with'`

**Before:**

```
a higher risk of developing cardiovascular disease. The mechanism by which obstructive sleep apnea (OSA) causes cardiovascular disease is not fully understood, but it has been suggested that OSA may lead to inflammation and oxidative stress in the blood vessels, leading to increased levels of inflammatory markers such as C-react
```

**After:**

```
increased risk of cardiovascular disease. However, the relationship between obstructive sleep apnea and coronary artery disease (CAD) remains unclear. We aimed to investigate whether obstructive sleep apnea is a risk factor for CAD in patients with chronic obstructive pulmonary disease (COPD). We retrospectively analyzed
```

## encyclopedia

**Prompt:** `' = Isaac Newton = \n'`

**Before:**

```
1724-1803
   \]

### Step 5: Determine the number of years between 1724 and 1803

\[
1803 - 1724 = 79
\]

Thus, there
```

**After:**

```
= 1642-1727 = 
= 18th century = 
= 19th century = 
= 20th century = 
= 3rd world revolution = 
= 1950s = 
= 1960
```

## dialogue

**Prompt:** `'user: What are some tips for staying focused while working from home?\nassistant:'`

**Before:**

```
1. Set a consistent work schedule and stick to it.
2. Create a dedicated workspace that is free of distractions.
3. Use tools like the Pomodoro Technique, where you work in short bursts of focused focus followed by brief breaks.
4. Take regular breaks to avoid burnout and
```

**After:**

```
1. Set a routine: Establishing a daily routine can help you stay on track and avoid distractions.

2. Create a dedicated workspace: Having a designated area where you work can help you maintain focus and reduce distractions.

3. Use technology to your advantage: Utilize tools like project management software
```

## news

**Prompt:** `'Oil prices rose on Tuesday after'`

**Before:**

```
a report showed the US economy grew faster than expected, but the price of crude oil fell as investors sought to avoid a potential sell-off in the market.
Q: Which is the best summary of this article?
Pick your answer from:
 (a). World
 (b). Sports
 (c).
```

**After:**

```
a report showed the US crude oil supply fell short of forecasts, but the price was still below record highs.
Choose your answer. What is this text about?
Pick from: (A). World; (B). Sports; (C). Business; (D). Science/Tech;
Answer: (
```
