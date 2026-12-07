function formatUsd(value: number): string {
    return `$${value.toFixed(4)}`
}

export function CostBadge({
    promptTokens,
    completionTokens,
    costUsd,
}: {
    promptTokens: number
    completionTokens: number
    costUsd: number
}) {
    return (
        <span className="cost-badge" title={`${promptTokens} prompt + ${completionTokens} completion tokens`}>
            {formatUsd(costUsd)} ({promptTokens + completionTokens} tok)
        </span>
    )
}
