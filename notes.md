in credit decisions we only observe repayment outcomes (Y) for approved applicants not the rejected ones.
if you repeatedly retran a credit-risk model only on those observed outcomes, the model may slowly lose visibility into certain borrower profiles.
we want to simulate multiple retraining cycles and measure whether this selective feedback hurts how well the model detects high-risk borrowers.


how we are testing - we are using UCI DCCC dataset with 30,000 existing credit card clients, 23 features, target Y

we have done initial audit and inspected all the columns and we found some undocumented codes and we don't understand what these values are for, so we need to decide how to handle the undocumented codes we found - X3 (0, 5, 6), X4 (0), and X6–X11 (-2, 0)

