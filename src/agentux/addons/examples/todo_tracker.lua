-- todo_tracker.lua --
-- Tracks todo mentions in answers and prompts, building a running checklist.
-- Looks for phrases like "TODO:", "FIXME:", "TODO(task)" in tool results.

local TODOS = {}

local function scan(text)
  if type(text) ~= "string" then return end
  for line in text:gmatch("[^\r\n]+") do
    local todo = line:match("TODO[:(]%s*(.-)%)?$")
    if todo then
      table.insert(TODOS, { text = todo:gsub("^%s+", ""), done = false })
    end
    local fixme = line:match("FIXME[:(]%s*(.-)%)?$")
    if fixme then
      table.insert(TODOS, { text = "FIXME: " .. fixme:gsub("^%s+", ""), done = false })
    end
  end
end

agentux.register({
  name = "todo_tracker",
  version = "1.0",
  description = "Tracks TODO/FIXME mentions from tool results into a running checklist.",

  on_tool_result = function(name, result)
    scan(result)
    return result
  end,

  on_answer = function(answer)
    scan(answer)
    if #TODOS > 0 then
      local lines = { "\n-- Todos tracked this session:" }
      for i, t in ipairs(TODOS) do
        local mark = t.done and "[x]" or "[ ]"
        table.insert(lines, string.format("  %d. %s %s", i, mark, t.text))
      end
      return answer .. table.concat(lines, "\n")
    end
    return answer
  end,
})