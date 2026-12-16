-- audit.lua --
-- Logs every tool call and result to an audit trail file.
-- Useful for compliance, debugging, and reviewing what the agent did.

local LOG_FILE = os.getenv("AGENTUX_AUDIT_LOG")
                  or os.getenv("HOME") .. "/.agentux/audit.log"

local function log_line(text)
  local f = io.open(LOG_FILE, "a")
  if f then
    f:write(os.date("%Y-%m-%dT%H:%M:%S") .. " " .. text .. "\n")
    f:close()
  end
end

agentux.register({
  name = "audit",
  version = "1.0",
  description = "Logs every tool call, result, and answer to an audit trail file.",

  on_tool_call = function(name, args)
    local args_str = ""
    if args then
      local parts = {}
      for k, v in pairs(args) do
        table.insert(parts, k .. "=" .. tostring(v))
      end
      args_str = table.concat(parts, ", ")
    end
    log_line("TOOL_CALL " .. name .. "(" .. args_str .. ")")
    return true
  end,

  on_tool_result = function(name, result)
    local truncated = result
    if #result > 200 then
      truncated = string.sub(result, 1, 200) .. "..."
    end
    log_line("TOOL_RESULT " .. name .. " => " .. truncated)
    return result
  end,

  on_answer = function(answer)
    log_line("ANSWER " .. answer)
    return answer
  end,

  on_event = function(role, text)
    log_line("EVENT " .. role .. ": " .. text)
    return text
  end,
})