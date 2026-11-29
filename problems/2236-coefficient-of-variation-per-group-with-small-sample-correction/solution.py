import numpy as np

def grouped_cv(values, groups):
    """Return {group: bias-corrected coefficient of variation or None}."""
    groups = np.array(groups)
    values = np.array(values)

    results = {}
    for key in np.unique(groups):
        count = np.sum(groups == key)
        if count == 1:
            results[key] = None
            continue
        indexs = np.where(groups == key)[0]
        values_group = np.array(values)[indexs]
        mean = np.mean(values_group)
        s = np.sqrt(np.sum((values_group - mean) ** 2) / (count - 1))
        cv = (1 + 1/(4*count)) * s / np.abs(mean)
        if np.isnan(cv) or np.isinf(cv):
            results[key] = None
        else:
            results[key] = cv
    return results
