// The page works without this. It shows the demo one conversation at a time, opens the source
// behind a citation, and adds copy buttons.
const frame = document.querySelector('.frame')
const chats = [...frame.querySelectorAll('.chat')]
const questions = frame.querySelector('.questions')

const buttons = chats.map((chat) => {
  const button = document.createElement('button')
  button.type = 'button'
  button.textContent = chat.dataset.label
  button.addEventListener('click', () => show(chat))
  questions.append(button)
  return button
})

function show(chosen) {
  chats.forEach((chat, i) => {
    chat.hidden = chat !== chosen
    buttons[i].setAttribute('aria-pressed', String(chat === chosen))
  })
}

frame.classList.add('stepped')
questions.hidden = false
show(chats[0])

for (const mark of frame.querySelectorAll('a.mark')) {
  mark.setAttribute('aria-label', `Source ${mark.textContent}`)
  mark.addEventListener('click', (event) => {
    event.preventDefault()
    const source = document.querySelector(mark.hash)
    source.open = true
    source.querySelector('summary').focus()
  })
}

for (const block of document.querySelectorAll('pre')) {
  if (!navigator.clipboard) break
  const wrapper = document.createElement('div')
  wrapper.className = 'code'
  const button = document.createElement('button')
  button.type = 'button'
  button.className = 'copy'
  button.textContent = 'Copy'
  button.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(block.textContent)
      button.textContent = 'Copied'
    } catch {
      button.textContent = 'Not copied'
    }
    setTimeout(() => (button.textContent = 'Copy'), 2000)
  })
  block.replaceWith(wrapper)
  wrapper.append(block, button)
}
