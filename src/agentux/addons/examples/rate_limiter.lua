-- rate_limiter.lua --
-- Limits how often the same tool can be called to avoid loops and abuse.

local CALLS = {}
local LIMIT = tonumber(os.getenv("AGENTUX_RATE_LIMIT") or "10") -- per tool per turn
local COOLDOWN = tonumber(os.getenv("AGENTUX_RATE_COOLDOWN") or "2") -- seconds

local function now()
  return os.clock()
end

agentux.register({
  name = "rate_limiter",
  version = "1.0",
  description = "Limits repeated tool calls to prevent loops.",

  on_tool_call = function(name, args)
    local key = name .. ":" .. (args.query or args.path or args.command or "")
    local t = CALLS[key] or { count = 0, last = 0 }
    local n = now()
    if n - t.last > COOLDOWN then
      t = { count = 0, last = n }
    end
    t.count = t.count + 1
    t.last = n
    CALLS[key] = t

    if t.count > LIMIT then
      agentux.log("rate_limiter: blocked " .. name .. " (call " .. t.count .. ")")
      return false
    end
    return true
  end,
})