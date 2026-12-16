-- timer.lua --
-- Times every tool call and reports slow ones (>2s).

local TIMINGS = {}

agentux.register({
  name = "timer",
  version = "1.0",
  description = "Times every tool call and reports slow ones (>2s).",

  on_tool_call = function(name, args)
    TIMINGS[name] = os.clock()
    return true
  end,

  on_tool_result = function(name, result)
    local start = TIMINGS[name]
    if start then
      local elapsed = os.clock() - start
      if elapsed > 2.0 then
        agentux.log("timer: slow call " .. name .. " took " .. string.format("%.2fs", elapsed))
      end
      TIMINGS[name] = nil
    end
    return result
  end,
})