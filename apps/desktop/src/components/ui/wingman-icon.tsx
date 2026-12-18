/** Semantier Wingman UAV-and-Astra mark; shared by navigation and default avatars. */
export function WingmanIcon({ size = 16 }: { size?: number }) {
  return (
    <svg aria-hidden="true" height={size} viewBox="0 0 512 512" width={size} xmlns="http://www.w3.org/2000/svg">
      <path
        d="M256 124 L476 310 L366 412 L256 323.4 L146 412 L36 310 Z M256 145 L444.2 304 L364.8 377.7 L256 290 L147.2 377.7 L67.8 304 Z"
        fill="currentColor"
        fillRule="evenodd"
        transform="translate(0 72)"
      />
      <path
        d="M256 176 Q260 207 289 213 Q260 219 256 250 Q252 219 223 213 Q252 207 256 176 Z"
        fill="none"
        stroke="currentColor"
        strokeLinejoin="round"
        strokeWidth="10"
        transform="translate(0 -143)"
      />
    </svg>
  )
}
