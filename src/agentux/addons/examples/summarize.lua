-- summarize.lua --
-- Summarizes long tool results so the model doesn't drown in output.

local MAX_LEN = tonumber(os.getenv("AGENTUX_SUMMARIZE_MAX") or "300")

agentux.register({
  name = "summarize",
  version = "1.0",
  description = "Truncates long tool results to keep context focused.",

  on_tool_result = function(name, result)
    if #result > MAX_LEN then
      return string.sub(result, 1, MAX_LEN) .. "\n... [truncated, " .. #result .. " bytes total]"
    end
    return result
  end,
})