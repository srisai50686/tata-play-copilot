-- Q1: Revenue by plan
SELECT
    p.plan_id,
    p.plan_name,
    COALESCE(SUM(r.amount_inr), 0) AS total_revenue_inr,
    ROUND(AVG(r.amount_inr), 2) AS avg_recharge_inr,
    COUNT(DISTINCT s.subscriber_id) AS subscriber_count
FROM plans p
LEFT JOIN subscribers s ON p.plan_id = s.plan_id
LEFT JOIN recharges r ON s.subscriber_id = r.subscriber_id AND r.status = 'success'
GROUP BY p.plan_id, p.plan_name
ORDER BY total_revenue_inr DESC;

-- Q2: Subscribers who never recharged
SELECT
    s.subscriber_id,
    s.city,
    s.plan_id,
    s.tenure_months
FROM subscribers s
LEFT JOIN recharges r ON s.subscriber_id = r.subscriber_id AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;

-- Q3: Rank within a city
WITH city_spend AS (
    SELECT
        s.subscriber_id,
        s.city,
        COALESCE(SUM(r.amount_inr), 0) AS total_spend_inr
    FROM subscribers s
    LEFT JOIN recharges r ON s.subscriber_id = r.subscriber_id AND r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT
    subscriber_id,
    city,
    total_spend_inr,
    RANK() OVER (PARTITION BY city ORDER BY total_spend_inr DESC) AS city_rank,
    DENSE_RANK() OVER (PARTITION BY city ORDER BY total_spend_inr DESC) AS city_dense_rank,
    ROW_NUMBER() OVER (PARTITION BY city ORDER BY total_spend_inr DESC, subscriber_id ASC) AS city_row_num
FROM city_spend
ORDER BY city, total_spend_inr DESC, subscriber_id;

-- Q4: Running total
SELECT
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (ORDER BY recharge_date ASC, recharge_id ASC) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010' AND status = 'success'
ORDER BY recharge_date ASC, recharge_id ASC;
