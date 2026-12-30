import unittest
import pandas as pd
from train_classification import split_data, make_model

class LendingPipelineTest(unittest.TestCase):
    def test_temporal_split_and_unknown_category(self):
        frame = pd.DataFrame({
            'issue_d': ['Jan-2020'] * 4 + ['Feb-2020'] * 4 + ['Mar-2020'] * 2,
            'early_default': [0, 1] * 5,
            'loan_amnt': [1000, 2000] * 5,
            'purpose': ['car'] * 8 + ['new_purpose'] * 2,
            'loan_status': ['paid'] * 10,
            'total_pymnt': [100] * 10
        })
        X_train, X_test, y_train, y_test = split_data(frame)
        self.assertEqual(len(X_train), 8)
        self.assertEqual(len(X_test), 2)
        self.assertNotIn('loan_status', X_train)
        self.assertNotIn('total_pymnt', X_train)
        model = make_model(X_train).fit(X_train, y_train)
        self.assertEqual(model.predict_proba(X_test).shape, (2, 2))

if __name__ == '__main__':
    unittest.main()
