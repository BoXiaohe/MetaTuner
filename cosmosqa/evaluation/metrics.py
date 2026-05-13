
def em(prediction, groundtruth):
    prediction = prediction.replace("Answer:", '').strip()
    prediction = prediction.replace("Answer", '').strip()
    if len(prediction) >= 1:
        return prediction.lower()[0] == groundtruth.lower()[0]
    return 0