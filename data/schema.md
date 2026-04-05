# Data Schema

## `sentence_labels_public.csv`

Columns:

- `stock_code`
- `year`
- `paragraph_id`
- `sent_id`
- `row_id`
- `source_key`
- `task_key`
- `matched_keywords`
- `matched_keyword_count`
- `sentence_len`
- `length_bucket`
- `adaptive_context_mode`
- `adaptive_context_reason`
- `flash_label`
- `flash_review`
- `plus_label`
- `plus_review`
- `plus_review_requested`
- `plus_review_reason`
- `final_decision_source`
- `final_label`
- `final_review`
- `final_is_provisional`

## `firm_year_metrics.csv`

Columns:

- `stock_code`
- `year`
- `total_candidates`
- `n_real`
- `n_invest`
- `n_hype`
- `n_context`
- `n_negative`
- `n_active`
- `ai_real_share`
- `ai_invest_share`
- `ai_hype_share`
- `ai_context_share`
- `ai_negative_share`
- `ai_real_active`
- `ai_invest_active`
- `ai_hype_active`
- `ai_wash_proxy`
- `n_review_requested`
- `n_final_from_plus_review`
- `n_final_from_flash_primary`

## `year_level_action_shares.csv`

Columns:

- `year`
- `total_candidates`
- `n_real`
- `n_invest`
- `n_hype`
- `n_context`
- `n_negative`
- `n_active`
- `ai_real_active`
- `ai_invest_active`
- `ai_hype_active`
