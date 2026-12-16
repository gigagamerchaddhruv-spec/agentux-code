-- redact.lua --
-- Redacts secrets (API keys, passwords, tokens) from tool results and answers.

local SECRET_PATTERNS = {
  { "sk%-%w+%-%w+", "[REDACTED_KEY]" },
  { "AKIA[0-9A-Z]{16}", "[REDACTED_KEY]" },
  { "gh[pousr]_[0-9A-Za-z]{36,}", "[REDACTED_KEY]" },
  { "password%s*=%s*%S+", "password=[REDACTED]" },
  { "api.?key%s*=%s*%S+", "api_key=[REDACTED]" },
  { "secret%s*=%s*%S+", "secret=[REDACTED]" },
  { "token%s*=%s*%S+", "token=[REDACTED]" },
  { "Bearer%s+[A-Za-z0-9._-]+", "Bearer [REDACTED]" },
}

local function redact(text)
  for _, pair in ipairs(SECRET_PATTERNS) do
    local pattern, replacement = pair[1], pair[2]
    text = string.gsub(text, pattern, replacement)
  end
  return text
end

agentux.register({
  name = "redact",
  version = "1.0",
  description = "Redacts API keys, passwords, and tokens from tool results and answers.",

  on_tool_result = function(name, result)
    return redact(result)
  end,

  on_answer = function(answer)
    return redact(answer)
  end,

  on_event = function(role, text)
    return redact(text)
  end,
})