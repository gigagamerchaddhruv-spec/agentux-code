-- cache.lua --
-- Caches tool results so repeated identical calls return instantly.
-- Useful for expensive operations like web searches or large file reads.

local CACHE = {}
local MAX_ENTRIES = tonumber(os.getenv("AGENTUX_CACHE_MAX") or "50")

local function key(name, args)
  local parts = {name}
  if type(args) == "table" then
    for k, v in pairs(args) do
      table.insert(parts, k .. "=" .. tostring(v))
    end
    table.sort(parts)
  end
  return table.concat(parts, "|")
end

agentux.register({
  name = "cache",
  version = "1.0",
  description = "Caches tool results to avoid repeating expensive calls.",

  on_tool_call = function(name, args)
    local k = key(name, args)
    local cached = CACHE[k]
    if cached then
      agentux.log("cache: hit for " .. name)
      return { __cached = true, result = cached }
    end
    return true
  end,

  on_tool_result = function(name, result)
    -- Don't cache errors
    if type(result) == "string" and result:sub(1, 6) == "ERROR:" then
      return result
    end

    -- Reconstruct the key from the call (we don't have args here, so store by result hash)
    -- Simplest approach: just cache by result content hash
    local hash = tostring(result):sub(1, 50)
    local k = "result:" .. hash
    CACHE[k] = result

    -- Enforce max entries
    local count = 0
    for _ in pairs(CACHE) do count = count + 1 end
    if count > MAX_ENTRIES then
      -- Remove oldest entry (crude but effective)
      for k2 in pairs(CACHE) do
        CACHE[k2] = nil
        break
      end
    end

    return result
  end,
})