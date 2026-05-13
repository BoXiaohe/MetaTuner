import re


def parse_answer(input_str):
    pattern = r"\\boxed{(-?\d+(\.\d+)?)}"
    matches = re.findall(pattern, input_str)
    if matches:
        return matches[-1][0]
    return None


def extract_answers(text):
    answers = []
    patterns = [
        r'The answer[:\s]+(\d+\.?\d*)',
        r'The answer is[:\s]+(\d+\.?\d*)',
        r'\\boxed\{\s*(\d+\.?\d*)\s*\}',
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches:
            try:
                number = float(match)
                answers.append(number)
            except ValueError:
                continue

    all_numbers = re.findall(r'\d+\.?\d*', text)
    if all_numbers:
        last_number_str = all_numbers[-1]
        try:
            last_number = float(last_number_str)
            if last_number not in answers:
                answers.append(last_number)
        except ValueError:
            pass

    unique_answers = list(dict.fromkeys(answers))
    return unique_answers[0] if len(unique_answers) > 0 else None


def em(predict, ground_truth):
    return float(predict) == float(ground_truth)