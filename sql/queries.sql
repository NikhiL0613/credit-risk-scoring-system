-- ============================================================
-- Credit Risk Scoring System - SQL Queries
-- ============================================================

-- QUERY 1: Overall portfolio summary
SELECT
    COUNT(*) as total_loans,
    SUM(loan_amnt) as total_portfolio_value,
    ROUND(AVG(loan_amnt), 2) as avg_loan_amount,
    ROUND(AVG(int_rate), 2) as avg_interest_rate,
    SUM(loan_status) as total_defaults,
    ROUND(AVG(loan_status) * 100, 2) as default_rate_pct
FROM loan_applications;

-- QUERY 2: Default rate by credit grade
SELECT
    grade,
    COUNT(*) as total_loans,
    SUM(loan_status) as defaults,
    ROUND(AVG(loan_status) * 100, 2) as default_rate_pct,
    ROUND(AVG(int_rate), 2) as avg_interest_rate,
    ROUND(AVG(annual_inc), 0) as avg_income
FROM loan_applications
GROUP BY grade
ORDER BY grade;

-- QUERY 3: Default rate by home ownership
SELECT
    home_ownership,
    COUNT(*) as total,
    ROUND(AVG(loan_status) * 100, 2) as default_rate_pct,
    ROUND(AVG(annual_inc), 0) as avg_income
FROM loan_applications
GROUP BY home_ownership
ORDER BY default_rate_pct DESC;

-- QUERY 4: Default rate by loan purpose
SELECT
    purpose,
    COUNT(*) as total,
    ROUND(AVG(loan_status) * 100, 2) as default_rate_pct,
    ROUND(AVG(loan_amnt), 0) as avg_loan_amount
FROM loan_applications
GROUP BY purpose
ORDER BY default_rate_pct DESC;

-- QUERY 5: High-risk applicants
SELECT
    loan_id, grade, int_rate, dti, delinq_2yrs,
    annual_inc, loan_amnt, loan_status
FROM loan_applications
WHERE grade IN ('E', 'F', 'G')
  AND dti > 30
  AND delinq_2yrs > 0
ORDER BY int_rate DESC
LIMIT 20;

-- QUERY 6: JOIN with credit bureau
SELECT
    a.loan_id, a.grade, a.annual_inc, a.loan_amnt,
    b.credit_score, b.total_debt, b.bankruptcies, a.loan_status
FROM loan_applications a
JOIN credit_bureau b ON a.loan_id = b.loan_id
WHERE b.credit_score < 600
ORDER BY b.credit_score
LIMIT 20;

-- QUERY 7: Payment behavior
SELECT
    payment_status,
    COUNT(*) as total_payments,
    ROUND(AVG(payment_amount), 2) as avg_payment,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER(), 2) as percentage
FROM payment_history
GROUP BY payment_status
ORDER BY total_payments DESC;

-- QUERY 8: Loans with most missed payments
SELECT
    a.loan_id, a.grade, a.loan_amnt, a.loan_status,
    COUNT(CASE WHEN p.payment_status = 'Missed' THEN 1 END) as missed_payments,
    COUNT(*) as total_payments
FROM loan_applications a
JOIN payment_history p ON a.loan_id = p.loan_id
GROUP BY a.loan_id, a.grade, a.loan_amnt, a.loan_status
HAVING missed_payments > 2
ORDER BY missed_payments DESC
LIMIT 15;

-- QUERY 9: Income brackets analysis
SELECT
    CASE
        WHEN annual_inc < 30000 THEN '< $30K'
        WHEN annual_inc < 50000 THEN '$30K-$50K'
        WHEN annual_inc < 75000 THEN '$50K-$75K'
        WHEN annual_inc < 100000 THEN '$75K-$100K'
        ELSE '$100K+'
    END as income_bracket,
    COUNT(*) as total,
    ROUND(AVG(loan_status) * 100, 2) as default_rate_pct,
    ROUND(AVG(loan_amnt), 0) as avg_loan
FROM loan_applications
GROUP BY income_bracket
ORDER BY MIN(annual_inc);

-- QUERY 10: Comprehensive risk profile (3-table JOIN)
SELECT
    a.grade,
    ROUND(AVG(b.credit_score), 0) as avg_credit_score,
    ROUND(AVG(a.annual_inc), 0) as avg_income,
    ROUND(AVG(a.dti), 2) as avg_dti,
    ROUND(AVG(a.loan_status) * 100, 2) as default_rate_pct
FROM loan_applications a
JOIN credit_bureau b ON a.loan_id = b.loan_id
LEFT JOIN payment_history p ON a.loan_id = p.loan_id
GROUP BY a.grade
ORDER BY a.grade;
