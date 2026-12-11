-- modbot database schema (stage 1). See the design doc, section "Данные и хранилище".

CREATE TABLE IF NOT EXISTS chats (
    chat_id          BIGINT PRIMARY KEY,
    title            TEXT,
    admin_chat_id    BIGINT,                       -- optional separate chat for alerts
    share_to_global  BOOLEAN NOT NULL DEFAULT TRUE, -- contribute to the joint model
    trust            REAL    NOT NULL DEFAULT 1.0,  -- weight of this chat's labels in the joint model
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chat_settings (
    chat_id          BIGINT NOT NULL REFERENCES chats(chat_id) ON DELETE CASCADE,
    category         TEXT   NOT NULL,
    alert_threshold  REAL   NOT NULL DEFAULT 0.50,
    auto_threshold   REAL,                          -- NULL = auto actions disabled
    auto_action      TEXT   NOT NULL DEFAULT 'delete' CHECK (auto_action IN ('delete', 'delete_ban')),
    PRIMARY KEY (chat_id, category)
);

CREATE TABLE IF NOT EXISTS admins (
    chat_id          BIGINT NOT NULL REFERENCES chats(chat_id) ON DELETE CASCADE,
    user_id          BIGINT NOT NULL,
    started_bot      BOOLEAN NOT NULL DEFAULT FALSE, -- bot can DM only users who pressed /start
    refreshed_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (chat_id, user_id)
);

CREATE TABLE IF NOT EXISTS messages (
    id               BIGSERIAL PRIMARY KEY,
    chat_id          BIGINT NOT NULL,
    message_id       BIGINT NOT NULL,
    user_id          BIGINT,
    text             TEXT,                          -- kept only for flagged / labelled / sampled messages
    sent_at          TIMESTAMPTZ NOT NULL,
    expires_at       TIMESTAMPTZ,                   -- retention, e.g. sent_at + 90 days
    UNIQUE (chat_id, message_id)
);

CREATE TABLE IF NOT EXISTS predictions (
    id               BIGSERIAL PRIMARY KEY,
    message_ref      BIGINT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    model_version    INTEGER,
    scores           JSONB  NOT NULL,               -- {category: score}
    explanation      JSONB  NOT NULL,               -- [{ngram, category, contribution, source}]
    bot_action       TEXT   NOT NULL CHECK (bot_action IN ('none', 'alert', 'delete', 'delete_ban')),
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS feedback (
    id               BIGSERIAL PRIMARY KEY,
    message_ref      BIGINT REFERENCES messages(id) ON DELETE SET NULL,
    chat_id          BIGINT NOT NULL,
    admin_id         BIGINT,
    signal           TEXT   NOT NULL,  -- alert_confirm, reply_command, not_violation, undo_auto, observed_ban, unflagged_sample
    label            TEXT   NOT NULL,  -- category or 'ok'
    weight           REAL   NOT NULL,
    applied          BOOLEAN NOT NULL DEFAULT FALSE,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS ngram_counts (
    scope            TEXT   NOT NULL,  -- 'global' or chat id
    ngram            TEXT   NOT NULL,  -- tokens joined by a space
    category         TEXT   NOT NULL,
    uf               REAL   NOT NULL DEFAULT 0,
    PRIMARY KEY (scope, ngram, category)
);

CREATE TABLE IF NOT EXISTS manual_rules (
    ngram            TEXT   NOT NULL,
    category         TEXT   NOT NULL,
    weight           REAL,             -- NULL = pattern blocked
    author_id        BIGINT,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (ngram, category)
);

CREATE TABLE IF NOT EXISTS model_versions (
    version          SERIAL PRIMARY KEY,
    snapshot         JSONB  NOT NULL,
    params           JSONB  NOT NULL,
    metrics          JSONB,
    reason           TEXT,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS audit_log (
    id               BIGSERIAL PRIMARY KEY,
    actor_id         BIGINT,           -- NULL = the bot itself
    chat_id          BIGINT,
    action           TEXT   NOT NULL,
    details          JSONB,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);
