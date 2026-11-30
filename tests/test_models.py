from src.config import MODEL_ORDER
from src.modeling import model_templates


def test_all_required_models_present():
    names = set(model_templates())
    required = {
        "Decision Tree",
        "Random Forest",
        "AdaBoost",
        "Gradient Boosting",
        "XGBoost",
        "PCA + Random Forest",
    }
    assert names == required
    assert list(model_templates()) == MODEL_ORDER
