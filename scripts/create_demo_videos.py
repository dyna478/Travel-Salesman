from advanced_tsp.animations import create_demo_videos


def main() -> None:
    # Run the demo creation
    results, best_solution = create_demo_videos()

    # Display final results
    print("\n🏆 FINAL RESULTS:")
    print("=" * 50)
    for alg, data in sorted(results.items(), key=lambda x: x[1]["distance"]):
        print(
            f"{alg:20} | Distance: {data['distance']:8.0f} | "
            f"Time: {data['time']:6.2f}s"
        )

    print("\n📈 Performance Summary:")
    distances = [data["distance"] for data in results.values()]
    times = [data["time"] for data in results.values()]

    print(f"   Best Distance: {min(distances):,.0f}")
    print(f"   Worst Distance: {max(distances):,.0f}")
    print(f"   Average Distance: {sum(distances) / len(distances):,.0f}")
    print(f"   Average Time: {sum(times) / len(times):.2f}s")

    # Calculate gap from known optimal (7542 for Berlin52)
    optimal = 7542
    best_distance = min(distances)
    gap_percentage = ((best_distance - optimal) / optimal) * 100
    print(f"   Gap from Optimal: {gap_percentage:.1f}%")

    print(
        f"\n🎯 Best Algorithm: "
        f"{min(results.items(), key=lambda x: x[1]['distance'])[0]}"
    )
    print("✅ Demo generation complete!")


if __name__ == "__main__":
    main()


